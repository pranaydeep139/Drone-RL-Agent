import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.widgets import Button
import torch
import time
import sys
import os

# Import our existing classes
from main import DroneEnvironment, DoubleDQNAgent, train_drone_agent

class RealTimeDroneVisualization:
    def __init__(self):
        self.env = DroneEnvironment()
        self.state_size = len(self.env._get_state())
        
        # Create untrained and trained agents
        self.untrained_agent = DoubleDQNAgent(self.state_size)
        self.trained_agent = None  # Will be loaded or trained
        
        # Visualization setup
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(16, 8))
        self.fig.suptitle('Real-Time Drone Navigation: Before vs After Training', fontsize=16)
        
        # Episode data
        self.untrained_data = {'pos': [], 'obstacles': None, 'done': False, 'episode': 0, 'reward': 0}
        self.trained_data = {'pos': [], 'obstacles': None, 'done': False, 'episode': 0, 'reward': 0}
        
        # Animation control
        self.animation_running = False
        self.current_step = 0
        self.max_steps_per_episode = 200
        
        # Setup the plots
        self.setup_plots()
        
        # Load or train agent
        self.load_or_train_agent()
        
    def setup_plots(self):
        """Initialize the visualization plots"""
        # Left plot - Untrained Agent
        self.ax1.set_xlim(0, 20)
        self.ax1.set_ylim(0, 20)
        self.ax1.set_aspect('equal')
        self.ax1.set_title('[RANDOM] Untrained Agent', fontsize=14, color='red')
        self.ax1.grid(True, alpha=0.3)
        
        # Right plot - Trained Agent  
        self.ax2.set_xlim(0, 20)
        self.ax2.set_ylim(0, 20)
        self.ax2.set_aspect('equal')
        self.ax2.set_title('[SMART] Trained Agent', fontsize=14, color='green')
        self.ax2.grid(True, alpha=0.3)
        
        # Add control buttons
        self.setup_buttons()
        
    def setup_buttons(self):
        """Create control buttons"""
        # Start/Stop button
        ax_button1 = plt.axes([0.25, 0.02, 0.1, 0.05])
        self.start_button = Button(ax_button1, 'Start Demo')
        self.start_button.on_clicked(self.toggle_animation)
        
        # Reset button
        ax_button2 = plt.axes([0.4, 0.02, 0.1, 0.05])
        self.reset_button = Button(ax_button2, 'Reset')
        self.reset_button.on_clicked(self.reset_demo)
        
        # Speed control info
        self.fig.text(0.6, 0.04, 'Press SPACE to pause/resume | ESC to quit', 
                     fontsize=10, ha='center')
        
    def load_or_train_agent(self):
        """Load existing trained agent or train a new one"""
        model_path = "trained_drone_agent.pth"
        
        if os.path.exists(model_path):
            print("🔄 Loading pre-trained agent...")
            self.trained_agent = DoubleDQNAgent(self.state_size)
            self.trained_agent.q_network.load_state_dict(torch.load(model_path, map_location='cpu'))
            self.trained_agent.epsilon = 0  # No exploration for demo
            print("✅ Trained agent loaded successfully!")
        else:
            print("🚀 No pre-trained model found. Training new agent...")
            print("⏰ This will take a few minutes...")
            
            # Train agent with progress updates
            self.trained_agent, _, _ = train_drone_agent(episodes=5000)  # Shorter training for demo
            
            # Save the trained model
            torch.save(self.trained_agent.q_network.state_dict(), model_path)
            print(f"💾 Trained agent saved to {model_path}")
            
        self.trained_agent.epsilon = 0  # Ensure no exploration during demo
        
    def reset_environments(self):
        """Reset both environments for new episode"""
        # Reset environments
        state1 = self.env.reset()
        state2 = self.env.reset()  # Same initial conditions
        
        # Store obstacle configuration to ensure both agents face identical challenges
        shared_obstacles = self.env.obstacles.copy()
        
        # Reset episode data
        self.untrained_data = {
            'pos': [self.env.drone_pos.copy()], 
            'obstacles': shared_obstacles.copy(),
            'done': False, 
            'episode': self.untrained_data['episode'] + 1,
            'reward': 0,
            'state': state1
        }
        
        self.trained_data = {
            'pos': [self.env.drone_pos.copy()], 
            'obstacles': shared_obstacles.copy(),
            'done': False,
            'episode': self.trained_data['episode'] + 1, 
            'reward': 0,
            'state': state2
        }
        
        self.current_step = 0
        return state1, state2
        
    def step_simulation(self):
        """Advance both simulations by one step"""
        if self.untrained_data['done'] and self.trained_data['done']:
            return False  # Both episodes finished
            
        # Step untrained agent
        if not self.untrained_data['done']:
            # Set environment to untrained agent's state
            self.env.drone_pos = self.untrained_data['pos'][-1].copy()
            self.env.obstacles = self.untrained_data['obstacles']
            self.env.steps = self.current_step
            
            # Untrained agent takes random action
            action1 = self.untrained_agent.act(self.untrained_data['state'])
            next_state1, reward1, done1 = self.env.step(action1)
            
            # Update untrained data
            self.untrained_data['pos'].append(self.env.drone_pos.copy())
            self.untrained_data['obstacles'] = self.env.obstacles.copy()
            self.untrained_data['reward'] += reward1
            self.untrained_data['done'] = done1
            self.untrained_data['state'] = next_state1
            
        # Step trained agent
        if not self.trained_data['done']:
            # Set environment to trained agent's state  
            self.env.drone_pos = self.trained_data['pos'][-1].copy()
            self.env.obstacles = self.trained_data['obstacles']
            self.env.steps = self.current_step
            
            # Trained agent uses learned policy
            action2 = self.trained_agent.act(self.trained_data['state'])
            next_state2, reward2, done2 = self.env.step(action2)
            
            # Update trained data
            self.trained_data['pos'].append(self.env.drone_pos.copy())
            self.trained_data['obstacles'] = self.env.obstacles.copy()
            self.trained_data['reward'] += reward2
            self.trained_data['done'] = done2
            self.trained_data['state'] = next_state2
            
        self.current_step += 1
        return True  # Continue simulation
        
    def draw_environment(self, ax, data, title_suffix=""):
        """Draw the current state of an environment"""
        ax.clear()
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 20)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        # Set title with current info
        status = "SUCCESS" if (data['done'] and 
                                len(data['pos']) > 1 and
                                np.sqrt((data['pos'][-1][0] - 18)**2 + (data['pos'][-1][1] - 18)**2) < 1.5) else "Running"
        if data['done'] and status != "SUCCESS":
            status = "FAILED"
            
        title = f"{title_suffix}\n{status} | Episode: {data['episode']} | Step: {len(data['pos'])-1} | Reward: {data['reward']:.1f}"
        ax.set_title(title, fontsize=12)
        
        if not data['obstacles']:
            return
            
        # Draw static obstacles
        for obs_x, obs_y in data['obstacles']['static']:
            rect = patches.Rectangle((obs_x-0.5, obs_y-0.5), 1, 1,
                                   linewidth=1, edgecolor='black', facecolor='gray', alpha=0.8)
            ax.add_patch(rect)
            
        # Draw dynamic obstacles (current positions)
        for obs in data['obstacles']['dynamic']:
            circle = patches.Circle(obs['pos'], obs['size'],
                                  linewidth=2, edgecolor='red', facecolor='lightcoral', alpha=0.7)
            ax.add_patch(circle)
            
        # Draw start and goal
        start_circle = patches.Circle((2, 2), 0.8, linewidth=2, edgecolor='green', facecolor='lightgreen')
        goal_circle = patches.Circle((18, 18), 1.5, linewidth=2, edgecolor='blue', facecolor='lightblue', alpha=0.3)
        ax.add_patch(start_circle)
        ax.add_patch(goal_circle)
        
        # Draw path
        if len(data['pos']) > 1:
            path = np.array(data['pos'])
            ax.plot(path[:, 0], path[:, 1], 'b-', linewidth=2, alpha=0.6, label='Path')
            
            # Draw drone current position
            current_pos = data['pos'][-1]
            drone_circle = patches.Circle(current_pos, 0.6, linewidth=3, 
                                        edgecolor='darkblue', facecolor='yellow', alpha=0.9)
            ax.add_patch(drone_circle)
            
            # Add direction arrow if moving
            if len(data['pos']) > 1:
                prev_pos = data['pos'][-2]
                dx = current_pos[0] - prev_pos[0]
                dy = current_pos[1] - prev_pos[1]
                if abs(dx) > 0.1 or abs(dy) > 0.1:  # Only draw if significant movement
                    ax.arrow(prev_pos[0], prev_pos[1], dx*0.8, dy*0.8, 
                           head_width=0.3, head_length=0.2, fc='red', ec='red', alpha=0.8)
        else:
            # Draw initial drone position
            drone_circle = patches.Circle((2, 2), 0.6, linewidth=3,
                                        edgecolor='darkblue', facecolor='yellow', alpha=0.9)
            ax.add_patch(drone_circle)
            
        # Add legend
        ax.legend(['Path', 'Drone'], loc='upper left', fontsize=8)
        
    def animate_frame(self, frame):
        """Animation function called by matplotlib"""
        if not self.animation_running:
            return
            
        # Step the simulation
        continue_sim = self.step_simulation()
        
        # Draw both environments
        self.draw_environment(self.ax1, self.untrained_data, "[RANDOM] Untrained Agent")
        self.draw_environment(self.ax2, self.trained_data, "[SMART] Trained Agent")
        
        # Check if episode should end
        if not continue_sim or self.current_step >= self.max_steps_per_episode:
            # Pause briefly to show final state
            if self.current_step >= self.max_steps_per_episode or (self.untrained_data['done'] and self.trained_data['done']):
                self.animation_running = False
                self.start_button.label.set_text('Start New Episode')
                
                # Print episode summary
                print(f"\nEpisode {self.untrained_data['episode']} Complete:")
                print(f"   Untrained: {len(self.untrained_data['pos'])-1} steps, reward: {self.untrained_data['reward']:.1f}")
                print(f"   Trained:   {len(self.trained_data['pos'])-1} steps, reward: {self.trained_data['reward']:.1f}")
                
    def toggle_animation(self, event):
        """Start/stop the animation"""
        if not self.animation_running:
            if self.untrained_data.get('done', True) and self.trained_data.get('done', True):
                # Start new episode
                self.reset_environments()
                print(f"Starting Episode {self.untrained_data['episode']}...")
                
            self.animation_running = True
            self.start_button.label.set_text('Running...')
            
        else:
            self.animation_running = False
            self.start_button.label.set_text('Resume')
            
    def reset_demo(self, event):
        """Reset the entire demo"""
        self.animation_running = False
        self.start_button.label.set_text('Start Demo')
        
        # Reset episode counters
        self.untrained_data['episode'] = 0
        self.trained_data['episode'] = 0
        
        # Reset environments
        self.reset_environments()
        
        # Clear plots
        self.ax1.clear()
        self.ax2.clear()
        self.setup_plots()
        
        print("Demo reset. Ready for new episodes.")
        
    def on_key_press(self, event):
        """Handle keyboard input"""
        if event.key == ' ':  # Spacebar
            self.toggle_animation(None)
        elif event.key == 'escape':  # Escape
            plt.close('all')
            sys.exit(0)
            
    def run(self):
        """Start the real-time visualization"""
        print("Starting Real-Time Drone Navigation Demo")
        print("=" * 50)
        print("Controls:")
        print("  • Click 'Start Demo' to begin")
        print("  • Click 'Reset' to restart")
        print("  • Press SPACE to pause/resume")
        print("  • Press ESC to quit")
        print("=" * 50)
        
        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
        # Setup initial state
        self.reset_environments()
        self.draw_environment(self.ax1, self.untrained_data, "[RANDOM] Untrained Agent")
        self.draw_environment(self.ax2, self.trained_data, "[SMART] Trained Agent")
        
        # Start animation
        self.animation = animation.FuncAnimation(
            self.fig, self.animate_frame, interval=200, blit=False, cache_frame_data=False
        )
        
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.1, top=0.9)
        plt.show()

def main():
    """Main function to run the real-time demo"""
    print("Real-Time Drone Navigation Visualization")
    print("Loading components...")
    
    try:
        # Create and run visualization
        demo = RealTimeDroneVisualization()
        demo.run()
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        raise

if __name__ == "__main__":
    main()