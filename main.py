import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import deque
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
from datetime import datetime

# Check if CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class DroneEnvironment:
    def __init__(self, width=20, height=20):
        self.width = width
        self.height = height
        self.start = (2, 2)
        self.goal = (18, 18)
        self.reset()
        
    def reset(self):
        self.drone_pos = list(self.start)
        self.obstacles = self._generate_dynamic_obstacles()
        self.steps = 0
        self.max_steps = 200
        self.visited = set()
        return self._get_state()
    
    def _generate_dynamic_obstacles(self):
        """Generate moving obstacles"""
        obstacles = []
        # Static obstacles
        static_obs = [(8, 8), (9, 8), (10, 8), (8, 9), (9, 9),
                     (12, 12), (13, 12), (14, 12), (12, 13), (13, 13)]
        
        # Dynamic obstacles (moving)
        dynamic_obs = [
            {'pos': [6, 15], 'velocity': [0.2, -0.1], 'size': 1},
            {'pos': [15, 6], 'velocity': [-0.1, 0.2], 'size': 1},
            {'pos': [10, 15], 'velocity': [0.1, -0.2], 'size': 1}
        ]
        
        return {'static': static_obs, 'dynamic': dynamic_obs}
    
    def _update_dynamic_obstacles(self):
        """Update positions of moving obstacles"""
        for obs in self.obstacles['dynamic']:
            obs['pos'][0] += obs['velocity'][0]
            obs['pos'][1] += obs['velocity'][1]
            
            # Bounce off walls
            if obs['pos'][0] <= 1 or obs['pos'][0] >= self.width-1:
                obs['velocity'][0] *= -1
            if obs['pos'][1] <= 1 or obs['pos'][1] >= self.height-1:
                obs['velocity'][1] *= -1
    
    def _get_state(self):
        """Get current state representation"""
        state = []
        
        # Drone position (normalized)
        state.extend([self.drone_pos[0]/self.width, self.drone_pos[1]/self.height])
        
        # Goal direction (normalized)
        goal_dx = (self.goal[0] - self.drone_pos[0]) / self.width
        goal_dy = (self.goal[1] - self.drone_pos[1]) / self.height
        goal_distance = np.sqrt(goal_dx**2 + goal_dy**2)
        state.extend([goal_dx, goal_dy, goal_distance])
        
        # Obstacle information (closest obstacles in 8 directions)
        directions = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
        for dx, dy in directions:
            min_dist = float('inf')
            
            # Check static obstacles
            for obs_x, obs_y in self.obstacles['static']:
                if np.sign(obs_x - self.drone_pos[0]) == np.sign(dx) or dx == 0:
                    if np.sign(obs_y - self.drone_pos[1]) == np.sign(dy) or dy == 0:
                        dist = np.sqrt((obs_x - self.drone_pos[0])**2 + 
                                     (obs_y - self.drone_pos[1])**2)
                        min_dist = min(min_dist, dist)
            
            # Check dynamic obstacles
            for obs in self.obstacles['dynamic']:
                obs_x, obs_y = obs['pos']
                if np.sign(obs_x - self.drone_pos[0]) == np.sign(dx) or dx == 0:
                    if np.sign(obs_y - self.drone_pos[1]) == np.sign(dy) or dy == 0:
                        dist = np.sqrt((obs_x - self.drone_pos[0])**2 + 
                                     (obs_y - self.drone_pos[1])**2)
                        min_dist = min(min_dist, dist)
            
            state.append(min(min_dist / 10.0, 1.0))  # Normalized distance
        
        # Add velocity information of nearest dynamic obstacle
        nearest_dynamic_dist = float('inf')
        nearest_vel = [0, 0]
        for obs in self.obstacles['dynamic']:
            dist = np.sqrt((obs['pos'][0] - self.drone_pos[0])**2 + 
                          (obs['pos'][1] - self.drone_pos[1])**2)
            if dist < nearest_dynamic_dist:
                nearest_dynamic_dist = dist
                nearest_vel = obs['velocity']
        
        state.extend(nearest_vel)
        
        return np.array(state, dtype=np.float32)
    
    def _is_collision(self, pos):
        """Check if position collides with obstacles"""
        x, y = pos
        
        # Boundary check
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return True
        
        # Static obstacle check
        for obs_x, obs_y in self.obstacles['static']:
            if abs(x - obs_x) < 1 and abs(y - obs_y) < 1:
                return True
        
        # Dynamic obstacle check
        for obs in self.obstacles['dynamic']:
            obs_x, obs_y = obs['pos']
            if abs(x - obs_x) < obs['size'] and abs(y - obs_y) < obs['size']:
                return True
        
        return False
    
    def step(self, action):
        """Execute action and return next state, reward, done"""
        self.steps += 1
        
        # Action mapping: 0=up, 1=down, 2=left, 3=right, 4=up-left, 5=up-right, 6=down-left, 7=down-right
        actions = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
        dx, dy = actions[action]
        
        new_pos = [self.drone_pos[0] + dx, self.drone_pos[1] + dy]
        
        # Update dynamic obstacles
        self._update_dynamic_obstacles()
        
        # Calculate reward
        reward = 0
        done = False
        
        # Check collision
        if self._is_collision(new_pos):
            reward = -50  # Collision penalty
            done = True
        else:
            self.drone_pos = new_pos
            
            # Goal reached
            goal_distance = np.sqrt((self.drone_pos[0] - self.goal[0])**2 + (self.drone_pos[1] - self.goal[1])**2)
            if goal_distance < 1.5:  # More lenient goal area
                reward = 100 + (200 - self.steps)  # Bonus for reaching goal quickly
                done = True
            else:
                # Distance-based reward (stronger signal)
                old_dist = np.sqrt((self.drone_pos[0] - dx - self.goal[0])**2 + 
                                 (self.drone_pos[1] - dy - self.goal[1])**2)
                new_dist = goal_distance
                distance_reward = (old_dist - new_dist) * 20  # Stronger distance reward
                
                # Goal-oriented reward (inverse distance)
                proximity_reward = max(0, 10 - new_dist)  # More reward when closer to goal
                
                reward = distance_reward + proximity_reward
                
                # Exploration bonus (reduced to prevent conflicts with goal-seeking)
                pos_tuple = (round(self.drone_pos[0]), round(self.drone_pos[1]))
                if pos_tuple not in self.visited:
                    reward += 1  # Smaller exploration bonus
                    self.visited.add(pos_tuple)
                
                # Small time penalty
                reward -= 0.1
        
        # Check if max steps reached
        if self.steps >= self.max_steps:
            done = True
            reward -= 50  # Penalty for not reaching goal in time
        
        next_state = self._get_state() if not done else None
        
        return next_state, reward, done

class DQN(nn.Module):
    def __init__(self, input_size, hidden_size=512, output_size=8):
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Linear(hidden_size//2, hidden_size//4),
            nn.ReLU(),
            nn.Linear(hidden_size//4, output_size)
        )
    
    def forward(self, x):
        return self.network(x)

class PrioritizedReplayBuffer:
    def __init__(self, capacity=10000, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = deque(maxlen=capacity)
        self.position = 0
    
    def push(self, state, action, reward, next_state, done):
        max_priority = max(self.priorities) if self.priorities else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.priorities.append(max_priority)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) == 0:
            return [], [], []
        
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        samples = [self.buffer[idx] for idx in indices]
        
        # Importance sampling weights
        total = len(self.buffer)
        weights = (total * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        
        return samples, indices, weights
    
    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority

class DoubleDQNAgent:
    def __init__(self, state_size, action_size=8, learning_rate=0.0005):
        self.state_size = state_size
        self.action_size = action_size
        self.epsilon = 1.0
        self.epsilon_decay = 0.9995  # Slower decay for better exploration
        self.epsilon_min = 0.05  # Higher minimum for continued exploration
        self.learning_rate = learning_rate
        self.gamma = 0.99  # Higher discount factor for longer-term planning
        self.batch_size = 64  # Larger batch size for more stable learning
        self.update_target_freq = 50  # More frequent updates
        self.steps = 0
        
        # Neural networks
        self.q_network = DQN(state_size, output_size=action_size).to(device)
        self.target_network = DQN(state_size, output_size=action_size).to(device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Experience replay
        self.memory = PrioritizedReplayBuffer()
        
        # Update target network
        self.update_target_network()
    
    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def act(self, state):
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        q_values = self.q_network(state_tensor)
        return np.argmax(q_values.cpu().data.numpy())
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)
    
    def replay(self):
        if len(self.memory.buffer) < self.batch_size:
            return
        
        experiences, indices, weights = self.memory.sample(self.batch_size)
        
        # Convert to numpy arrays first to avoid tensor creation warning
        states_array = np.array([e[0] for e in experiences])
        actions_array = np.array([e[1] for e in experiences])
        rewards_array = np.array([e[2] for e in experiences])
        next_states_array = np.array([e[3] for e in experiences if e[3] is not None])
        dones_array = np.array([e[4] for e in experiences])
        
        states = torch.FloatTensor(states_array).to(device)
        actions = torch.LongTensor(actions_array).to(device)
        rewards = torch.FloatTensor(rewards_array).to(device)
        next_states = torch.FloatTensor(next_states_array).to(device) if len(next_states_array) > 0 else torch.FloatTensor([]).to(device)
        dones = torch.BoolTensor(dones_array).to(device)
        weights_tensor = torch.FloatTensor(weights).to(device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Double DQN: use main network to select action, target network to evaluate
        next_q_values = torch.zeros(self.batch_size).to(device)
        if len(next_states) > 0:
            next_actions = self.q_network(next_states).max(1)[1].detach()
            next_q_values[~dones] = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze()
        
        target_q_values = rewards + (self.gamma * next_q_values)
        
        # Calculate TD errors for priority update
        td_errors = torch.abs(current_q_values.squeeze() - target_q_values).detach().cpu().numpy()
        
        # Weighted loss
        loss = (weights_tensor * F.mse_loss(current_q_values.squeeze(), target_q_values, reduction='none')).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update priorities
        self.memory.update_priorities(indices, td_errors + 1e-6)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.steps += 1
        if self.steps % self.update_target_freq == 0:
            self.update_target_network()

def train_drone_agent(episodes=2000):
    env = DroneEnvironment()
    state_size = len(env._get_state())
    agent = DoubleDQNAgent(state_size)
    
    scores = []
    successful_episodes = []
    
    print("🚁 Training Drone Navigation Agent...")
    print(f"State size: {state_size}")
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps_taken = 0
        
        while True:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps_taken += 1
            
            if done:
                break
        
        scores.append(total_reward)
        
        # Check if goal was reached
        goal_distance = np.sqrt((env.drone_pos[0] - env.goal[0])**2 + (env.drone_pos[1] - env.goal[1])**2)
        goal_reached = goal_distance < 1.5
        if goal_reached:
            successful_episodes.append(episode)
        
        # Train the agent
        if len(agent.memory.buffer) > agent.batch_size:
            agent.replay()
        
        # Progress reporting
        if episode % 100 == 0:
            avg_score = np.mean(scores[-100:])
            success_rate = len([e for e in successful_episodes if e >= episode-100]) / 100 * 100
            print(f"Episode {episode:4d} | Avg Score: {avg_score:7.2f} | "
                  f"Success Rate: {success_rate:5.1f}% | Epsilon: {agent.epsilon:.3f}")
    
    return agent, scores, successful_episodes

def test_drone_agent(agent, episodes=10, render=True):
    env = DroneEnvironment()
    test_results = []
    
    print("\n🧪 Testing Trained Agent...")
    
    for episode in range(episodes):
        state = env.reset()
        path = [env.drone_pos.copy()]
        total_reward = 0
        steps = 0
        
        while True:
            # Use trained policy (no exploration)
            agent.epsilon = 0
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            
            path.append(env.drone_pos.copy())
            total_reward += reward
            steps += 1
            state = next_state
            
            if done:
                break
        
        goal_distance = np.sqrt((env.drone_pos[0] - env.goal[0])**2 + (env.drone_pos[1] - env.goal[1])**2)
        goal_reached = goal_distance < 1.5
        
        test_results.append({
            'episode': episode,
            'path': path,
            'reward': total_reward,
            'steps': steps,
            'success': goal_reached,
            'obstacles': env.obstacles
        })
        
        print(f"Test {episode+1}: {'SUCCESS' if goal_reached else 'FAILED'} | "
              f"Steps: {steps:3d} | Reward: {total_reward:6.1f}")
    
    return test_results

def visualize_drone_navigation(test_results, show_multiple=True, save_path="drone_navigation_paths.png"):
    if show_multiple:
        # Show multiple test runs
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, result in enumerate(test_results[:6]):
            ax = axes[i]
            visualize_single_episode(ax, result, f"Test Episode {i+1}")
    else:
        # Show single best episode
        successful_tests = [r for r in test_results if r['success']]
        if successful_tests:
            best_test = min(successful_tests, key=lambda x: x['steps'])
        else:
            best_test = test_results[0]
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        visualize_single_episode(ax, best_test, "Best Navigation Path")
        save_path = "best_drone_navigation_path.png"
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📊 Navigation visualization saved as: {save_path}")
    
    # Also show the plot
    plt.show()

def visualize_single_episode(ax, result, title):
    env_width, env_height = 20, 20
    
    # Draw grid
    ax.set_xlim(0, env_width)
    ax.set_ylim(0, env_height)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # Draw static obstacles
    for obs_x, obs_y in result['obstacles']['static']:
        rect = patches.Rectangle((obs_x-0.5, obs_y-0.5), 1, 1, 
                               linewidth=1, edgecolor='black', facecolor='gray')
        ax.add_patch(rect)
    
    # Draw dynamic obstacles (final positions)
    for obs in result['obstacles']['dynamic']:
        circle = patches.Circle(obs['pos'], obs['size'], 
                              linewidth=2, edgecolor='red', facecolor='lightcoral', alpha=0.7)
        ax.add_patch(circle)
    
    # Draw start and goal
    start_circle = patches.Circle((2, 2), 0.8, linewidth=2, edgecolor='green', facecolor='lightgreen')
    goal_circle = patches.Circle((18, 18), 0.8, linewidth=2, edgecolor='blue', facecolor='lightblue')
    ax.add_patch(start_circle)
    ax.add_patch(goal_circle)
    
    # Draw path
    path = np.array(result['path'])
    ax.plot(path[:, 0], path[:, 1], 'b-', linewidth=3, alpha=0.8, label='Drone Path')
    ax.plot(path[:, 0], path[:, 1], 'ro', markersize=4, alpha=0.6)
    
    # Mark final position
    final_pos = path[-1]
    ax.plot(final_pos[0], final_pos[1], 'ko', markersize=8, label='Final Position')
    
    ax.set_title(f"{title}\n{'SUCCESS' if result['success'] else 'FAILED'} | "
                f"Steps: {result['steps']} | Reward: {result['reward']:.1f}")
    ax.legend()

def plot_training_progress(scores, successful_episodes, save_path="training_progress.png"):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    
    # Training scores
    ax1.plot(scores, alpha=0.6)
    # Moving average
    window = 100
    if len(scores) >= window:
        moving_avg = [np.mean(scores[i:i+window]) for i in range(len(scores)-window+1)]
        ax1.plot(range(window-1, len(scores)), moving_avg, 'r-', linewidth=2, label='Moving Average')
    ax1.set_title('Training Scores Over Time')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.legend()
    ax1.grid(True)
    
    # Success rate over time
    success_rate = []
    window = 100
    for i in range(window, len(scores)+1):
        recent_successes = len([e for e in successful_episodes if i-window <= e < i])
        success_rate.append(recent_successes / window * 100)
    
    ax2.plot(range(window, len(scores)+1), success_rate, 'g-', linewidth=2)
    ax2.set_title('Success Rate Over Time')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Success Rate (%)')
    ax2.grid(True)
    
    # Score distribution
    ax3.hist(scores, bins=50, alpha=0.7, edgecolor='black')
    ax3.axvline(np.mean(scores), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(scores):.1f}')
    ax3.set_title('Score Distribution')
    ax3.set_xlabel('Total Reward')
    ax3.set_ylabel('Frequency')
    ax3.legend()
    ax3.grid(True)
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📈 Training progress plot saved as: {save_path}")
    
    # Also show the plot
    plt.show()

def save_individual_episodes(test_results, save_dir="results"):
    """Save individual episode visualizations"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Save best and worst episodes
    successful_tests = [r for r in test_results if r['success']]
    
    if successful_tests:
        # Best episode (shortest path)
        best_test = min(successful_tests, key=lambda x: x['steps'])
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        visualize_single_episode(ax, best_test, f"Best Episode (Steps: {best_test['steps']})")
        plt.tight_layout()
        best_path = os.path.join(save_dir, "best_episode.png")
        plt.savefig(best_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"💎 Best episode saved as: {best_path}")
        
        # Worst successful episode (longest path)
        worst_success = max(successful_tests, key=lambda x: x['steps'])
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        visualize_single_episode(ax, worst_success, f"Worst Successful Episode (Steps: {worst_success['steps']})")
        plt.tight_layout()
        worst_path = os.path.join(save_dir, "worst_successful_episode.png")
        plt.savefig(worst_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📉 Worst successful episode saved as: {worst_path}")
    
    # Failed episodes
    failed_tests = [r for r in test_results if not r['success']]
    if failed_tests:
        failed_test = failed_tests[0]  # Take first failed episode
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        visualize_single_episode(ax, failed_test, f"Failed Episode (Steps: {failed_test['steps']})")
        plt.tight_layout()
        failed_path = os.path.join(save_dir, "failed_episode.png")
        plt.savefig(failed_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"❌ Failed episode saved as: {failed_path}")

def analyze_performance(test_results):
    """Analyze agent performance metrics"""
    successful_tests = [r for r in test_results if r['success']]
    failed_tests = [r for r in test_results if not r['success']]
    
    print("\n📊 Performance Analysis:")
    print("=" * 50)
    print(f"Success Rate: {len(successful_tests)}/{len(test_results)} ({len(successful_tests)/len(test_results)*100:.1f}%)")
    
    if successful_tests:
        avg_steps_success = np.mean([r['steps'] for r in successful_tests])
        avg_reward_success = np.mean([r['reward'] for r in successful_tests])
        print(f"Average Steps (Successful): {avg_steps_success:.1f}")
        print(f"Average Reward (Successful): {avg_reward_success:.1f}")
    
    if failed_tests:
        avg_steps_failed = np.mean([r['steps'] for r in failed_tests])
        avg_reward_failed = np.mean([r['reward'] for r in failed_tests])
        print(f"Average Steps (Failed): {avg_steps_failed:.1f}")
        print(f"Average Reward (Failed): {avg_reward_failed:.1f}")
    
    # Path efficiency analysis
    if successful_tests:
        optimal_distance = np.sqrt((18-2)**2 + (18-2)**2)  # Straight line distance
        actual_distances = []
        for result in successful_tests:
            path = np.array(result['path'])
            total_distance = np.sum(np.sqrt(np.sum(np.diff(path, axis=0)**2, axis=1)))
            actual_distances.append(total_distance)
        
        avg_efficiency = optimal_distance / np.mean(actual_distances) * 100
        print(f"Path Efficiency: {avg_efficiency:.1f}% (compared to optimal)")

# Main execution function
def main():
    print("🚁 Advanced RL: Autonomous Drone Navigation")
    print("=" * 60)
    print("Features: Deep Q-Networks, Double DQN, Prioritized Experience Replay")
    print("Environment: Dynamic obstacles, continuous state space, multi-objective optimization")
    print()
    
    # Create timestamped results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"drone_rl_results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    print(f"📁 Results will be saved to: {results_dir}")
    
    # Train the agent
    print("\nPhase 1: Training...")
    agent, scores, successful_episodes = train_drone_agent(episodes=5000)
    
    print("\n✅ Training Complete!")
    
    # Test the agent
    print("\nPhase 2: Testing...")
    test_results = test_drone_agent(agent, episodes=20)
    
    # Analysis
    analyze_performance(test_results)
    
    # Save performance summary to text file
    summary_path = os.path.join(results_dir, "performance_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        successful_tests = [r for r in test_results if r['success']]
        failed_tests = [r for r in test_results if not r['success']]
        
        f.write("Drone Navigation RL Results\n")
        f.write("=" * 40 + "\n")
        f.write(f"Training Episodes: 5000\n")
        f.write(f"Test Episodes: {len(test_results)}\n")
        f.write(f"Success Rate: {len(successful_tests)}/{len(test_results)} ({len(successful_tests)/len(test_results)*100:.1f}%)\n")
        
        if successful_tests:
            avg_steps_success = np.mean([r['steps'] for r in successful_tests])
            avg_reward_success = np.mean([r['reward'] for r in successful_tests])
            f.write(f"Average Steps (Successful): {avg_steps_success:.1f}\n")
            f.write(f"Average Reward (Successful): {avg_reward_success:.1f}\n")
        
        if failed_tests:
            avg_steps_failed = np.mean([r['steps'] for r in failed_tests])
            avg_reward_failed = np.mean([r['reward'] for r in failed_tests])
            f.write(f"Average Steps (Failed): {avg_steps_failed:.1f}\n")
            f.write(f"Average Reward (Failed): {avg_reward_failed:.1f}\n")
    
    print(f"📝 Performance summary saved as: {summary_path}")
    
    # Visualizations
    print("\n📈 Generating and Saving Visualizations...")
    
    # Training progress
    training_plot_path = os.path.join(results_dir, "training_progress.png")
    plot_training_progress(scores, successful_episodes, save_path=training_plot_path)
    
    # Navigation paths
    navigation_plot_path = os.path.join(results_dir, "drone_navigation_paths.png")
    visualize_drone_navigation(test_results, show_multiple=True, save_path=navigation_plot_path)
    
    # Individual episodes
    save_individual_episodes(test_results, save_dir=results_dir)
    
    print(f"\n🎯 Demo Complete! All results saved in: {results_dir}")
    
    return agent, scores, test_results

# Run the complete demo
if __name__ == "__main__":
    agent, training_scores, test_results = main()