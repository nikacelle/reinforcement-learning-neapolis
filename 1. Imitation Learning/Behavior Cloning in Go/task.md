# Behavior Cloning in Go

**Idea:** teach a network to play 9×9 Go by copying an expert, then let it play against a bot.

**Expert:** the Go engine Pachi with 1000 random games per move (about 8 kyu), playing against
itself. Its games are played on the first run and kept in `rollout_data.npz`.

**Rules** ([Wikipedia](https://en.wikipedia.org/wiki/Rules_of_Go)):
- two players place stones in turn;
- a group without free neighbouring points (*liberties*) is removed; a move that leaves its own
  group without liberties is not allowed;
- *ko*: a move may not take back a single stone just captured;
- two passes end the game; the larger area (stones and the empty points they surround) wins;
  white gets 6.5 points (*komi*).

![Liberties, atari and capture](task_files/go_rules.png)

| | |
|---|---|
| **Board** | 9×9 labels from the view of the player to move: `0` empty, `1` own stone, `2` opponent stone, `3` ko point (no move there now) |
| **Actions** | `0`–`80` the points (`row * 9 + col`), `81` pass |

**Tasks**, each followed by its checks: 1. the network, 2. the choice of a move, 3. the training.

**How to complete a task:** implement the named class or function as its docstring says. The
docstring is the contract (inputs, outputs, shapes) that the checks test.


```
%reload_ext autoreload
%autoreload 2
```


```
# Make the course root importable, so that `import source` works from this folder.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))

# Scientific computing libs
import numpy as np
import torch
from types import SimpleNamespace

# Importing course utilities
import utils

# Importing our source code
import source

# ======== Your controls: change these to run the notebook your way ========
# True: the small run, seconds that only check that your code is correct;
# grading always uses it (its 16 expert games, only the checked first steps).
# False: the full run with FULL_RUN below, which trains a good policy.
IS_UNITTEST = True
# Device of the full run. 'auto' (the default) takes the first available of
# 'cuda' (NVIDIA GPU), 'xla' (TPU), 'mps' (Apple GPU, only when Python runs on
# macOS itself) and 'cpu'; the setup prints the one it took. The small run
# always uses the CPU. Playing the games always runs on the CPU.
DEVICE = 'auto'
# Settings of the full run: the network, the training and its length.
# Free to change. Games not in rollout_data.npz yet are played once
# (minutes per 1000) and added to it.
FULL_RUN = dict(
    # the expert games
    DEMONSTRATION_GAMES=1000,  # Pachi games to learn from (the first 1000 are cached)
    # the network
    WIDTH=128,                 # channels C of the features of every point
    NUM_BLOCKS=10,             # residual Bottleneck blocks in the ResNet body (one stage)
    KERNEL_SIZE=3,             # kernel of the middle convolution of every Bottleneck
    PADDING=1,                 # keeps the 9x9 board size through the convolutions
    BOTTLENECK=0.25,           # channels in the middle of a Bottleneck: int(WIDTH * BOTTLENECK)
    # the training (train_imitation_learning)
    BATCH_SIZE=128,            # boards per optimization step
    LEARNING_RATE=2e-3,        # of AdamW
    WEIGHT_DECAY=0.01,         # of AdamW
    CLIP_NORM=1.0,             # maximal norm of the gradient
    EPOCHS=20,                 # epochs of the full training (none in the small run)
)
# Settings of the small run. Keep them: grading compares your results with
# the teacher's results of exactly these settings.
SMALL_RUN = dict(
    DEMONSTRATION_GAMES=16,
    WIDTH=32,
    NUM_BLOCKS=10,
    KERNEL_SIZE=3,
    PADDING=1,
    BOTTLENECK=0.25,
    BATCH_SIZE=128,
    LEARNING_RATE=2e-3,
    WEIGHT_DECAY=0.01,
    CLIP_NORM=1.0,
    EPOCHS=0,
)
# ==========================================================================
# Grading always uses the small run, whatever IS_UNITTEST is set to above.
IS_UNITTEST = IS_UNITTEST or utils.checker.is_unittest_run()
# The settings of this run, SMALL_RUN or FULL_RUN, as one namespace:
# run_params.WIDTH, run_params.EPOCHS, ... (printed below the controls).
run_params = SimpleNamespace(**(SMALL_RUN if IS_UNITTEST else FULL_RUN))



# The seed of this run: the checks below use it, so that the graded run differs from yours.
inputs = utils.checker.load_answer('xinputs.npz')
seed = int(inputs['seed'])

# Your answers; the checks compare them with the public answers in yanswer.npz.
answer = {}


# Short names for the modules we use below.
# Go environment, utilities for Go live there
go_env = source.code.simulators.go_env
```


```
# The data (expert demonstrations): games of the Go engine Pachi against itself, with 1000 random
# games per move (about 8 kyu). The games are played on the first run (a few minutes, in parallel)
# and kept in rollout_data.npz; later runs with the same parameters read them from there.
# One row per move of the expert:
#   boards  - what the expert saw, shape (N, 9, 9), always from the point of view of the player to move
#   actions - what the expert did: 0..80 is a point of the board, 81 is a pass
#   games   - the game of every move, 0 .. NUM_GAMES - 1 (NUM_GAMES: DEMONSTRATION_GAMES of the run)
# eval_seeds are the seeds of the test games, so that every agent plays the same games.

NUM_GAMES = run_params.DEMONSTRATION_GAMES
data = go_env.load_demonstrations(
    num_games=NUM_GAMES,
    playouts=go_env.DEMONSTRATION_PLAYOUTS,
    seed=1000)
boards, actions = data['boards'], data['actions']
eval_seeds = np.arange(5000, 5100)

boards = torch.tensor(boards).long()
print(f"{len(actions)} expert moves from {NUM_GAMES} games, board shape {boards.shape[1:]}")

print(f'{boards.shape}\t<- boards N samples 9x9')
print(f'{actions.shape}\t\t<- actions N samples row * 9 + col')
print(f'{eval_seeds.shape}\t\t\t<- seed')
```




```
# Visualization of one sample

sample_id = 120

# Symbol substitutions for the board configuration
symbols = np.array(['.', 'X', 'O', '*', '!'])

# Extraction of row and column
row = actions[sample_id] // 9
col = actions[sample_id] % 9

# Map reinterpretation
move_map = boards[sample_id].clone()
move_map[row, col] = 4

# Visualization
print(f"Sample_id: {sample_id}")
print(f"Action (row * 9 + col): {actions[sample_id]} ({row} * 9 + {col})")
print('\n'.join(' '.join(row) for row in symbols[move_map]))
print('\n. -- empty\nO -- opponent\nX -- agent\n! -- the move')

```


```
# The settings of this run (SMALL_RUN or FULL_RUN of the controls above):
print(run_params)

# The checks always look at the network and the first training steps of the small run
# (SMALL_RUN), so that grading can compare them with the teacher's. The full training at the
# end of the notebook uses the settings of this run, RUN.
FIRST_EPOCH_MAX_STEPS = 10  # optimization steps of the checked first epoch


# The device of the full training: always the CPU in the small run, DEVICE otherwise.
device = source.code.device.select_device('cpu' if IS_UNITTEST else DEVICE)
print(f"Training device: {source.code.device.describe(device)}"
      + (" (the small run always uses the CPU)" if IS_UNITTEST else f" (DEVICE = {DEVICE!r})"))

```

# Task 1: The Network

**Implement** (details in the docstrings):

| what | file |
|---|---|
| `ConvNet` for Go | [source/code/networks/go/networks.py](../../source/code/networks/go/networks.py) |
| `ResNet` (the body), `Residual` block, `Bottleneck` block | [source/code/networks/core/modules.py](../../source/code/networks/core/modules.py) |


```
# The policy is a small convolutional network. The seed of the run fixes its initial weights, so
# that every new policy of a size starts from the same weights.
def make_policy(settings):
    """A new, untrained policy of the network `settings` (run_params, or SMALL_RUN for the checks)."""
    torch.manual_seed(seed)
    return source.code.networks.go.networks.ConvNet(
        in_channels=go_env.NUM_BOARD_CLASSES,
        mid_channels=settings.WIDTH,
        kernel_size=settings.KERNEL_SIZE,
        padding=settings.PADDING,
        bottleneck=settings.BOTTLENECK,
        n_modules=[settings.NUM_BLOCKS])
# ^^^ YOUR TASK TO IMPLEMENT THIS CONV NET FOLLOWING THE DOCUMENTATION


# The network of the checks: the one of the small run.
policy = make_policy(SimpleNamespace(**SMALL_RUN))
policy.eval()
# print(policy)
# print('parameters:', sum(parameter.numel() for parameter in policy.parameters()))
policy(boards[[0]]).shape
```


```
# Checks of the network. Its weights are random, so the checks look only at what does not
# depend on them.
modules = source.code.networks.core.modules
signal = torch.randn(2, 4, 9, 9, generator=torch.Generator().manual_seed(seed))

# Check: Residual adds its input to the output of the block. The block is fixed here: a 1x1
# convolution that doubles the signal, so the result must be x + 2x = 3x.
doubling = torch.nn.Conv2d(4, 4, kernel_size=1, bias=False)
with torch.no_grad():
    doubling.weight.copy_(2 * torch.eye(4).reshape(4, 4, 1, 1))
answer['residual_adds_input'] = bool(torch.allclose(modules.Residual(doubling)(signal), 3 * signal))

# Check: when the block changes the number of channels (4 -> 8), Residual projects its input to
# 8 channels too, so that the two can be added.
widening = modules.Residual(modules.Bottleneck(4, 8, kernel_size=3, padding=1))
answer['residual_widening_shape'] = np.array(widening(signal).shape)

# Check: ConvNet gives 82 logits per board: one per point of the 9x9 board, the pass last.
answer['logits_shape'] = np.array(policy(boards[:8]).shape)

# Check: the number of parameters, which fixes the architecture: the embedding, the NUM_BLOCKS
# bottleneck blocks of the ResNet body and the two heads.
answer['num_parameters'] = sum(parameter.numel() for parameter in policy.parameters())

utils.checker.print_progress(
    'Checks of the network', answer,
    prefixes=('residual_adds_input', 'residual_widening_shape', 'logits_shape', 'num_parameters'),
    is_small_run=IS_UNITTEST)

```

# Task 2: Choosing a Move

The network gives a logit (score) for every action; these functions turn the logits into one move.

**Implement:**

| what | file |
|---|---|
| `sample_action`, common to all games | [source/code/rl/utils.py](../../source/code/rl/utils.py) |
| `choose_action` for Go | [source/code/networks/go/utils.py](../../source/code/networks/go/utils.py) |


```
# Baseline: the policy before training plays almost randomly.
# We play 20 test games against the opponent bot and count the wins.

agent = lambda board: source.code.networks.go.utils.choose_action(policy, board)
# ^^^ Your task is to implement this functionality

print(f"Win rate before training: {go_env.win_rate(agent, eval_seeds[:20]):.0%}")
# print(f"Evaluate level: {go_env.()}")
```


```
# Checks of sample_action and choose_action.
sample_action = source.code.rl.utils.sample_action
choose_action = source.code.networks.go.utils.choose_action

# Check: with T = 0, sample_action takes the action with the highest logit.
logits = np.random.default_rng(seed).normal(size=(5, go_env.NUM_ACTIONS))
answer['sample_action_greedy'] = np.array([sample_action(row, T=0) for row in logits])

# Check: with T = 1 and T = 2, the actions are sampled from softmax(logits / T): their
# frequencies in 2000 draws are within 0.05 of the probabilities.
# Check: an action with the logit -inf (here action 0, as for an illegal move) is never drawn.
torch.manual_seed(seed)
small = torch.tensor(logits[0, :6]).float()
small[0] = -np.inf
frequencies_ok, never_illegal = True, True
for T in (1.0, 2.0):
    samples = np.array([sample_action(small, T=T) for _ in range(2000)])
    frequencies = np.bincount(samples, minlength=6) / len(samples)
    expected = torch.softmax(small / T, dim=0).numpy()
    frequencies_ok &= bool(np.abs(frequencies - expected).max() < 0.05)
    never_illegal &= bool((samples != 0).all())
answer['sample_action_frequencies_ok'] = frequencies_ok
answer['sample_action_never_illegal'] = never_illegal

# Check: on 50 boards of the expert where the top-left point (move 0) is taken, choose_action
# with T = 0 returns the legal move with the highest logit of the policy (illegal moves are
# masked before the choice).
test_boards = data['boards'][data['boards'][:, 0, 0] != go_env.EMPTY][:50]
with torch.no_grad():
    policy.eval()
    test_logits = policy(torch.tensor(test_boards).long())
legal = np.stack([go_env.legal_mask(board) for board in test_boards])
best_legal = np.where(legal, test_logits.numpy(), -np.inf).argmax(axis=1)
chosen = np.array([choose_action(policy, board) for board in test_boards])
answer['choose_action_is_best_legal'] = bool(np.array_equal(chosen, best_legal))

# Check: choose_action never returns an illegal move.
answer['choose_action_is_legal'] = bool(legal[np.arange(len(chosen)), chosen].all())

utils.checker.print_progress(
    'Checks of sample_action and choose_action', answer,
    prefixes=('sample_action_greedy', 'sample_action_frequencies_ok', 'sample_action_never_illegal',
              'choose_action_is_best_legal', 'choose_action_is_legal'),
    is_small_run=IS_UNITTEST)

```

# Task 3: Training

**Implement** `train_imitation_learning` in
[source/code/rl/trainer.py](../../source/code/rl/trainer.py): the cross-entropy between the
policy and the expert's moves, in mini-batches.


```
# Train the policy on the expert's moves (behavior cloning): every epoch goes over all moves once,
# in a new random order, in mini-batches. The loss is the cross-entropy between the predictions of
# the policy and the moves of the expert. The policy is put in training mode by the function.

# First one epoch: its result is checked in the next cell. It stops after FIRST_EPOCH_MAX_STEPS
# optimization steps, to keep the checks short. The loss of every step is recorded for the checks
# (the training computes it anyway).
first_epoch_step_losses = []
epoch_losses = source.code.rl.trainer.train_imitation_learning(
    policy,
    observations=boards,
    actions=actions,
    epochs=1,
    batch_size=SMALL_RUN['BATCH_SIZE'],
    learning_rate=SMALL_RUN['LEARNING_RATE'],
    seed=seed,
    weight_decay=SMALL_RUN['WEIGHT_DECAY'],
    clip_norm=SMALL_RUN['CLIP_NORM'],
    max_steps=FIRST_EPOCH_MAX_STEPS,
    step_callbacks=[source.code.rl.callbacks.make_loss_recorder(first_epoch_step_losses)],
)
# ^^^ YOUR TASK IS TO IMPLEMENT THIS FUNCTION

print(f"Loss after the first epoch: {epoch_losses[0]:.3f}")

```


```
# Checks of train_imitation_learning after the first epoch. They use only the losses that the
# training computed itself: the returned loss of the epoch and the recorded loss of every step.

# Check: the function returns the mean loss of every epoch: here one finite number, the mean of
# the losses of its steps.
answer['training_returns_epoch_loss'] = bool(
    len(epoch_losses) == 1 and np.isfinite(epoch_losses[0])
    and np.isclose(epoch_losses[0], np.mean(first_epoch_step_losses)))

# Check: the training lowers the loss: the mean loss of the last 3 of the FIRST_EPOCH_MAX_STEPS
# steps is lower than the loss of the first step.
answer['training_lowers_loss'] = bool(
    len(first_epoch_step_losses) == FIRST_EPOCH_MAX_STEPS
    and np.mean(first_epoch_step_losses[-3:]) < first_epoch_step_losses[0])

utils.checker.print_progress(
    'Checks of train_imitation_learning', answer,
    prefixes=('training_returns_epoch_loss', 'training_lowers_loss'),
    is_small_run=IS_UNITTEST)

```


```
# The full training, from the very beginning: a new policy of the size WIDTH and NUM_BLOCKS, trained
# for EPOCHS epochs (FULL_RUN). Skipped in the small run: there the checked steps above are enough.
# 10% of the games are held out for validation. All moves of a game go to the same side: two
# moves of one game are almost the same situation, so a split by moves would leak validation
# data into the training.
# After every epoch the loss and the accuracy are measured on both sets with the same weights, so
# that they can be compared point to point. `step_losses` keeps the loss of every optimization
# step, `snapshots` a copy of the policy after every 10 epochs; the progress bar shows the loss,
# the accuracy and the time left, and the plot of the curves is updated during the training.
snapshots, step_losses, history = {}, [], {}
if not IS_UNITTEST:
    games = data['games']
    train_index, validation_index = source.code.rl.utils.split_by_games(
        games, validation_share=0.1, seed=seed)
    print(f"Training: {len(np.unique(games[train_index]))} games, {len(train_index)} moves; "
          f"validation: {len(np.unique(games[validation_index]))} games, {len(validation_index)} moves")
    train_data = (boards[train_index], actions[train_index])
    validation_data = (boards[validation_index], actions[validation_index])

    policy = make_policy(run_params)
    callbacks = source.code.rl.callbacks
    validate = callbacks.make_validation_callback(policy, train_data, validation_data, history)
    keep_snapshot = source.code.rl.callbacks.make_snapshot_callback(policy, snapshots, every=10)
    steps_per_epoch = -(-len(train_index) // run_params.BATCH_SIZE)  # optimization steps of an epoch
    show_progress = callbacks.make_progress_callback(
        epochs=run_params.EPOCHS, steps_per_epoch=steps_per_epoch, history=history)
    live_plot = callbacks.make_live_plot_callback(
        step_losses, history, steps_per_epoch=steps_per_epoch)
    epoch_losses = source.code.rl.trainer.train_imitation_learning(
        policy,
        observations=train_data[0],
        actions=train_data[1],
        epochs=run_params.EPOCHS,
        batch_size=run_params.BATCH_SIZE,
        learning_rate=run_params.LEARNING_RATE,
        seed=seed,
        weight_decay=run_params.WEIGHT_DECAY,
        clip_norm=run_params.CLIP_NORM,
        epoch_callbacks=[validate, keep_snapshot, show_progress, live_plot],
        step_callbacks=[
            callbacks.make_loss_recorder(step_losses), show_progress.step, live_plot.step],
        )
    print(f"After {run_params.EPOCHS} epochs: loss {history['train_loss'][-1]:.3f} on the training games, "
          f"{history['validation_loss'][-1]:.3f} on the validation games; accuracy "
          f"{history['train_accuracy'][-1]:.1%} and {history['validation_accuracy'][-1]:.1%}")
```


```
# The first test after training: 20 games against the Go engine Pachi with 500 random games per
# move (about 9 kyu). The games run in parallel. Skipped in the small run.
if not IS_UNITTEST:
    agent = lambda board: source.code.networks.go.utils.choose_action(policy, board)
    rate = go_env.pachi_win_rate(agent, eval_seeds[:20], playouts=500)
    print(f"Win rate against Pachi 500 after training: {rate:.0%}")
```


```
# The real test: let the trained policy play 100 games against Pachi with 500 random games per
# move. The games run in parallel. Skipped in the small run.
if not IS_UNITTEST:
    agent = lambda board: source.code.networks.go.utils.choose_action(policy, board)
    rate = go_env.pachi_win_rate(agent, eval_seeds, playouts=500)
    print(f"Win rate against Pachi 500 after training ({len(eval_seeds)} games): {rate:.0%}")
```


```
# The same test for the copies kept during training: does more training make the agent stronger?
# Skipped in the small run.
if not IS_UNITTEST:
    for num_epochs, snapshot in sorted(snapshots.items()):
        def snapshot_choice(board, snapshot=snapshot):
            return source.code.networks.go.utils.choose_action(snapshot, board)

        rate = go_env.pachi_win_rate(snapshot_choice, eval_seeds, playouts=500)
        print(f"After {num_epochs:>3} epochs: win rate against Pachi 500 {rate:.0%}")
```


```

```


```
# How strong is the trained policy in Go ranks? It plays 10 games against the Go engine Pachi
# at each of three strengths (500, 2000 and 8000 random games per move). Its Elo is fitted
# from the wins and converted into kyu / dan. The games run in parallel, about a minute;
# the first run also compiles Pachi (the package pachi-numba), about a minute and a half.
# Skipped in the small run, because it takes minutes.
if IS_UNITTEST:
    print("ELO evaluation skipped in the small run.")
else:
    agent = lambda board: source.code.networks.go.utils.choose_action(policy, board)
    result = go_env.estimate_rank(agent, num_games=10)

    bound = " (a bound: the agent won all games or none)" if result["is_bound"] else ""
    print(f"Elo: {result['elo']:.0f} ± {result['elo_standard_error']:.0f}, rank: {result['rank']}{bound}")
    print(f"Wins out of 10 against Pachi (random games per move: wins): {result['wins']}")
```


```
# MLflow: the reward of every kept copy (mean return of 40 test games against the bot) against the
# optimizer steps of the training, and the Elo of the final policy measured above, so that all
# algorithms share one plot. Skipped in the small run.
if not IS_UNITTEST:
    tracker = source.code.tracking.start_run(
        'Go', 'BC: behavior cloning', params={'epochs': run_params.EPOCHS, 'width': run_params.WIDTH, 'num_blocks': run_params.NUM_BLOCKS})
    go_task = source.code.rl.tasks.GoTask()
    for num_epochs, snapshot in sorted(snapshots.items()):
        reward = source.code.rl.tasks.evaluate(
            go_task, snapshot, eval_seeds[:40], seed=seed, show_progress=False)['mean_return']
        tracker.log_metric('reward', reward, step=num_epochs * steps_per_epoch)
        print(f"After {num_epochs:>3} epochs: mean return {reward:.2f} against the bot")
    final_step = run_params.EPOCHS * steps_per_epoch
    tracker.log_metric('elo', result['elo'], step=final_step)
    tracker.end()
    source.code.tracking.log_references('Go', final_step)
    print(source.code.tracking.describe('Go'))

```


```
# Watch the trained policy play against Pachi: one row for every strength of Pachi (500, 2000
# and 8000 random games per move, the opponents of estimate_rank). Every row plays 10 games and
# shows the 5 with the best score margin of the agent, the best on the left. The games run in
# parallel. Skipped in the small run.
if not IS_UNITTEST:
    agent = lambda board: source.code.networks.go.utils.choose_action(policy, board)
    recordings = go_env.record_games_against_pachi(
        agent, playouts=(500, 2000, 8000), num_games=5, candidates=10, seed=int(eval_seeds[0]))
    display(go_env.show_rollouts(
        recordings, num_columns=5, panel_size=2.5, dpi=80, interval_ms=300))
```


```
# Save the answers for the grader.
utils.checker.save_npz(answer, str(utils.checker.get_data_dir() / 'answer.npz'))
```


```

```
