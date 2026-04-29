# PPO on Robotics Tasks

The goal of this project was to learn about Proximal Policy Optimization by implementing it from scratch and testing it on a few robotics environments from [Gymnasium Robotics](https://robotics.farama.org/).

I started with simpler tasks like FetchReach, where the agent only needs to move its end-effector to a target position, and then moved to FetchPush, where it also has to manipulate an object.

## Results

PPO converged well on FetchReach, which is a relatively easy task with dense rewards. FetchPush was a different story. The agent struggled to make meaningful progress, which makes sense: most episodes the block never gets touched, so the reward signal is too sparse to learn from. Solving it will likely require Hindsight Experience Replay (HER), which turns failed episodes into useful training signal by relabeling the goal with what actually happened.

### FetchReach (converged)

![alt text](imgs/tensor_board_reach.png)

![alt text](imgs/eval.gif)

### FetchPush (did not converge)

![alt text](imgs/tensor_board_reach.png)
## How PPO Works

TO-DO
