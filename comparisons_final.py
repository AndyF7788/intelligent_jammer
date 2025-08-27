import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

"""
This code has:
- Perfect Detection
- Simple Sniffing
- Real-Time Victim Transmission
- Reinforcement Learning (Q-Learning with Boltzmann/Epsilon Greedy/UCB)
"""

# Define frequency channels 
channels = [2.4e9, 2.41e9, 2.42e9, 2.43e9, 2.44e9]  # Example frequencies in GHz

# Victim transmitter that switches techniques during transmission
def dynamic_victim_transmitter(switch_points, time_slots=100, slot_duration=0.5):
    """
    Simulates victim's frequency hopping with strategy switching.
    
    Args:
        switch_points: A list of time slots where the victim changes its strategy.
        time_slots: Total number of time slots for transmission.
        slot_duration: Duration of each slot (in seconds).
    
    Returns:
        List of transmission frequencies.
    """

    # List to store the sequence of transmission frequencies
    transmissions = []
    
    current_strategy = 'hop_1_slot'  # Start with one strategy
    strategy_sequence = ['hop_1_slot', 'stay_then_hop_slot', 'hop_2_slots']  # Available strategies
    strategy_index = 0  # Start with the first strategy
    multiple_hop = 0  # Used for 'hop_2_slots' strategy to calculate channel hopping
    
    # Iterate through the time slots
    for i in range(time_slots):
        # Check if the current time slot is a switch point
        if i in switch_points:
            strategy_index = (strategy_index + 1) % len(strategy_sequence)  # Switch to the next strategy
            current_strategy = strategy_sequence[strategy_index]
            print(f"Switched to {current_strategy} at time slot {i}")
            multiple_hop = 0  # Reset multiple_hop counter for the new strategy

        # Determine the frequency based on the current strategy
        if current_strategy == 'hop_1_slot':
            channel = channels[i % len(channels)]  # Switch frequency every slot
        elif current_strategy == 'stay_then_hop_slot':
            channel = channels[(i // 2) % len(channels)]  # Stay on one frequency for 2 slots
        elif current_strategy == 'hop_2_slots':
            # Hop by 2 slots each time, cycling back if needed
            channel = channels[multiple_hop % len(channels)]
            multiple_hop += 2  # Increment by 2 to hop every 2 slots

        # Append the determined channel to the transmissions list
        transmissions.append(channel)

        #Optional: Simulate real transmission time
        #time.sleep(slot_duration)
    
    # Return the complete list of transmission frequencies
    return transmissions

# Jammer Sniffing Phase: Simulates the jammer's ability to detect the victim's transmission
# Assumes perfect detection of all victim transmissions (no missed frequencies)
def jammer_sniff(victim_transmissions):
    """
    Logs the victim's transmissions by time slot and frequency.
    
    Args:
        victim_transmissions: A list of victim's transmission frequencies over time slots.
    
    Returns:
        A list of tuples, where each tuple contains the time slot and the detected frequency.
    """

    # List to store observations of the victim's transmissions
    observations = []

     # Iterate through each transmission (frequency) of the victim
    for time_slot, freq in enumerate(victim_transmissions):
        # Record the time slot and the corresponding frequency as a tuple
        observations.append((time_slot, freq))
        
        # Optional: Debug print to display sniffed frequencies during testing
        # Uncomment for debugging: 
        # print(f"Time Slot {time_slot}: Sniffed frequency {freq:.2f} GHz")
        
        # Optional: Simulate real-time sniffing by introducing a delay
        # Uncomment for real-time simulation:
        # time.sleep(0.1)

    # Return the complete log of observed frequencies
    return observations

# Define Q-learning parameters
#alpha = 0.1  # learning rate 0.1
#gamma = 0.85  # discount factor 0.85
#temperature = 1.0  # Initial temperature for Boltzmann selection
#temp_min = 0.01     # Minimum temperature for Boltzmann selection
#temp_decay = 0.97   # Decay rate for temperature

# Initialize Q-table for frequency hopping detection
num_channels = len(channels)  # Total number of frequency channels

def reset_q_table():
    """
    Resets the Q-table as a defaultdict with zero-initialized Q-values for all actions.
    
    Returns:
        A Q-table where each state maps to an array of zeros (one for each action).
    """

    return defaultdict(lambda: np.zeros(num_channels))

# Helper function to map frequencies to index in Q-table
def freq_to_index(freq):
    """
    Maps a frequency to its corresponding index in the channel list.
    
    Args:
        freq: Frequency value.
        
    Returns:
        Index of the frequency in the global 'channels' list.
    """

    return channels.index(freq)

# Boltzmann action selection function
def boltzmann_action_selection(state, Q, temperature):
    """
    Selects an action (frequency) using Boltzmann exploration to balance exploration and exploitation.
    Does this based on the current Q-table and the temperature parameter.
    
    Args:
        state: Current state of the system.
        Q: The Q-table containing Q-values for all states and actions.
        temperature: Parameter controlling the randomness of action selection.
    
    Returns:
        Selected action index.
    """

    q_values = Q[state]
    exp_values = np.exp(q_values / temperature)  # Compute exponential of Q-values scaled by temperature
    probabilities = exp_values / np.sum(exp_values)  # Normalize to get probabilities
    action = np.random.choice(len(q_values), p=probabilities)  # Select action based on probabilities
    return action

# ε-greedy action selection function
def epsilon_greedy_action_selection(state, Q, epsilon):
    """
    Selects an action using ε-greedy exploration.
    Args:
        state: Current state of the system.
        Q: The Q-table containing Q-values for all states and actions.
        epsilon: Probability of choosing a random action (exploration).
    Returns:
        Selected action index.
    """
    if np.random.rand() < epsilon:  # Exploration
        return np.random.randint(len(Q[state]))
    else:  # Exploitation
        return np.argmax(Q[state])

# UCB action selection function
def ucb_action_selection(state, Q, counts, total_steps, c=2):
    """
    Selects an action using Upper Confidence Bound (UCB) exploration.
    Args:
        state: Current state of the system.
        Q: The Q-table containing Q-values for all states and actions.
        counts: A dictionary tracking the count of times each action has been selected.
        total_steps: Total steps taken so far.
        c: Exploration parameter controlling trade-off between exploration and exploitation.
    Returns:
        Selected action index.
    """
    q_values = Q[state]
    ucb_values = np.zeros(len(q_values))
    
    for action in range(len(q_values)):
        if counts[state][action] == 0:
            ucb_values[action] = float('inf')  # Encourage trying unvisited actions
        else:
            ucb_values[action] = q_values[action] + c * np.sqrt(np.log(total_steps + 1) / counts[state][action])
    
    return np.argmax(ucb_values)

# Q-learning function for intelligent jamming with different action selection strategies
def q_learning_jammer(sniffed_data, alpha=0.1, gamma=0.98, temp = 1.0, temp_min=0.1, temp_decay=0.91, check_pattern_change = 10, pattern_change_threshold = 0.51, forgiveness_success_threshold = 1.0, forgiveness_window = 20, epsilon=0.1, c=2, strategy="Boltzmann"):
    """
    Implements Q-learning with Boltzmann action selection to learn and adapt to frequency hopping patterns.
    
    Args:
        sniffed_data: List of (time_slot, frequency) tuples representing the victim's transmission over time slots.
        alpha: Learning rate for Q-value updates.
        gamma: Discount factor for future rewards.
        temp: Initial temperature for Boltzmann exploration.
        temp_min: Minimum allowable temperature for exploration.
        temp_decay: Decay rate for the temperature.
        check_pattern_change: Number of recent results to consider when detecting changes in the victim's pattern.
        pattern_change_threshold: Threshold for detecting significant changes in the victim's pattern.
        forgiveness_success_threshold: Success rate threshold to exit the forgiveness phase.
        forgiveness_window: Sliding window size for calculating recent success rates during the forgiveness phase.
        epsilon: Exploration rate for ε-greedy action selection, defining the probability of choosing a random action.
        c: Exploration parameter for UCB, controlling the trade-off between exploration and exploitation.
        strategy: Action selection strategy to use. Options include:
                 - "Boltzmann": Uses Boltzmann exploration with a temperature parameter.
                 - "Epsilon_Greedy": Uses ε-greedy exploration.
                 - "UCB": Uses Upper Confidence Bound exploration.
    
    Returns:
        Q: The learned Q-table.
        success_rate: Overall success rate of the jammer.
        success_by_slot: List indicating success (1) or failure (0) for each time slot.
        cumulative_avg_reward: List of cumulative average rewards over time, showing the jammer's overall learning progress.
    """
    
    # Initalize variables
    temperature = temp
    total_successes = 0 # Count of successful jams
    recent_results = [] # Track recent jamming success rates; used to detect pattern changes
    success_by_slot = [] # Log success/failure for each slot (1 = success, 0 = failure)
    reward_progression = []  # Track rewards over time
    cumulative_avg_reward = []  # Track cumulative average rewards
    Q = reset_q_table() # Initialize the Q-table

    counts = defaultdict(lambda: np.zeros(num_channels))  # Track action counts for UCB

    forgiveness_phase = True # Start in forgiveness phase to ignore incorrect guesses

    # Variables to track frequency repetition
    consecutive_count = 1  # Track how many consecutive slots the same frequency is observed
    previous_freq = sniffed_data[0][1]  # Track the previous frequency observed; starts with first frequency

    print(strategy) # Show the action selection strategy

    # Main loop over sniffed data
    for i in range(1, len(sniffed_data) - 1):
        current_freq = sniffed_data[i][1] # Current frequency
        next_freq = sniffed_data[i + 1][1] if i + 1 < len(sniffed_data) else None # Next frequency (if available)

        # If the frequency remains the same, increment consecutive count; otherwise, reset
        if current_freq == previous_freq:
            consecutive_count += 1
        else:
            consecutive_count = 1  # Reset count if the frequency changes

       # Define current and next states as tuples of (frequency, consecutive count)
        state = (freq_to_index(current_freq), consecutive_count)
        next_state = (freq_to_index(next_freq), consecutive_count + 1 if next_freq == current_freq else 1)

        # Dynamic Pattern Detection: Check for a significant drop in recent accuracy
        # INCREASE check_pattern_change IF NEEDED TO ACCOUNT FOR "LARGER" ALGORITHMS ON FOLLOWING 2 LINES
        if not forgiveness_phase and len(recent_results) >= check_pattern_change:
            avg_success = np.mean(recent_results[-check_pattern_change:]) # Calculate the average success rate over the most recent time slots

             # Compare the average success rate to the predefined threshold
            if avg_success < pattern_change_threshold:
                print(f"Pattern change detected at time slot {i}. Re-entering forgiveness phase.")
                forgiveness_phase = True # Switch back to the forgiveness phase
                print(Q) # Print the current Q-table before resetting for analysis
                Q = reset_q_table() # Reset Q-table for new pattern
                recent_results.clear() # Clear recent success history

                if strategy == "Boltzmann":
                    temperature = temp # Reset temperature for boltzmanns due to new algorithm
                

        # Forgiveness Phase: Attempt to jam without tracking misses
        if forgiveness_phase:
            
            # Update Q-table with a small reward for observed transitions
            #reward = 1  # Reward to reinforce observed transitions
            #Q[state][freq_to_index(next_freq)] = (1 - alpha) * Q[state][freq_to_index(next_freq)] + alpha * (reward + gamma * np.max(Q[next_state])) # Update table with observed values

            if strategy == "Boltzmann":
                action = boltzmann_action_selection(state, Q, temperature)
                # Decay temperature, ensuring it does not fall below temp_min
                temperature = max(temp_min, temperature * temp_decay)
            elif strategy == "Epsilon_Greedy":
                action = epsilon_greedy_action_selection(state, Q, epsilon)
            elif strategy == "UCB":
                action = ucb_action_selection(state, Q, counts, i, c)
                counts[state][action] += 1
            else: # Default to Boltzmann
                action = boltzmann_action_selection(state, Q, temperature)
                # Decay temperature, ensuring it does not fall below temp_min
                temperature = max(temp_min, temperature * temp_decay)

            # Reward shaping
            if action == freq_to_index(next_freq):
                reward = 1  # Exact match
                total_successes += 1
                recent_results.append(1)
                success_by_slot.append(1)
            else:
                reward = -1 # Penalize for incorrect match
                recent_results.append(0)
                success_by_slot.append(0)

            # Q-value update with expanded state representation using predictions
            Q[state][action] = (1 - alpha) * Q[state][action] + alpha * (reward + gamma * np.max(Q[next_state]))

            reward_progression.append(reward)  # Track the reward
            cumulative_avg_reward.append(np.mean(reward_progression)) # Calculate and update cumulative average reward

            # Exit forgiveness phase based on success rate in sliding window
            if len(recent_results) >= forgiveness_window:
                avg_success = np.mean(recent_results[-forgiveness_window:])
                if avg_success >= forgiveness_success_threshold:
                    print(f"Learned Algorithm in about {len(recent_results)-forgiveness_window} Time Slots. Exiting Forgiveness Phase at Time Slot {i}")
                    forgiveness_phase = False
                    recent_results.clear()  # Clear recent results to track future changes
            
            #success_by_slot.append(0)  # No jamming attempt in listening phase
            previous_freq = current_freq # Update the `previous_freq` variable to track the victim's frequency for the next iteration

            continue

        # Normal Jamming Phase: Use the learned Q-table to optimize jamming
        #action = np.argmax(Q[state])  # Exploitation for maximum accuracy
        if strategy == "Boltzmann":
            action = boltzmann_action_selection(state, Q, temperature)
            # Default is Boltzmann
            action = boltzmann_action_selection(state, Q, temperature)
            # Decay temperature, ensuring it does not fall below temp_min
            temperature = max(temp_min, temperature * temp_decay)
        elif strategy == "Epsilon_Greedy":
            action = epsilon_greedy_action_selection(state, Q, epsilon)
        elif strategy == "UCB":
            action = ucb_action_selection(state, Q, counts, i, c)
            counts[state][action] += 1
        else: # Default is Boltzmann
            action = boltzmann_action_selection(state, Q, temperature)
            # Decay temperature, ensuring it does not fall below temp_min
            temperature = max(temp_min, temperature * temp_decay)

        # Reward shaping
        if action == freq_to_index(next_freq):
            reward = 1  # Exact match
            total_successes += 1
            recent_results.append(1)
            success_by_slot.append(1)
        else:
            reward = -1 # Penalize for incorrect match
            recent_results.append(0)
            success_by_slot.append(0)

        # Q-value update with expanded state representation using predictions
        Q[state][action] = (1 - alpha) * Q[state][action] + alpha * (reward + gamma * np.max(Q[next_state]))

        reward_progression.append(reward)  # Track the reward
        cumulative_avg_reward.append(np.mean(reward_progression)) # Calculate and update cumulative average reward

        # Update previous frequency for the next iteration
        previous_freq = current_freq

    print("\nFinal Q-Table:\n", Q)

    # Overall success rate
    success_rate = total_successes / (len(sniffed_data) - 1) * 100
    return Q, success_rate, success_by_slot, cumulative_avg_reward

# Function to plot success per time slot
def plot_success_by_slot(success_by_slot, name):
    plt.plot(success_by_slot, marker='o', linestyle='-', color='b')
    plt.title("Success per Time Slot For " + name)
    plt.xlabel("Time Slot")
    plt.ylabel("Success (1) or Failure (0)")
    plt.ylim(-0.1, 1.1)
    plt.grid(True)
    plt.show()

# Function to plot cumulative average reward
def plot_cumulative_avg_reward(cumulative_avg_reward, name):
    plt.plot(cumulative_avg_reward, color='blue')
    plt.title("Cumulative Average Reward Over Time Slots For " + name)
    plt.xlabel("Time Slot")
    plt.ylabel("Cumulative Average Reward")
    plt.grid(True)
    plt.show()

# Main simulation
if __name__ == "__main__":

    # Step 1: Simulate victim's transmission with dynamic strategy switching
    #switch_points = [20, 40]  # Switch strategy at time slots 20 and 40
    #victim_hops = dynamic_victim_transmitter(switch_points, time_slots=50)  # 50 time slots in total
    switch_points = [1000, 2000]  # Switch strategy at time slots 20 and 40
    victim_hops = dynamic_victim_transmitter(switch_points, time_slots=3000)  # 3000 time slots in total

    # Step 2: Jammer sniffs the victim's transmission (perfect detection assumed)
    sniffed_data = jammer_sniff(victim_hops)

    # Boltzmann
    Q_boltzmann, success_boltzmann, success_by_slot_boltzmann, avg_reward_boltzmann = q_learning_jammer(sniffed_data, strategy="Boltzmann")

    # ε-greedy
    Q_egreedy, success_egreedy, success_by_slot_egreedy, avg_reward_egreedy = q_learning_jammer(sniffed_data, strategy="Epsilon_Greedy", epsilon=0.1)

    # UCB
    Q_ucb, success_ucb, success_by_slot_ucb, avg_reward_ucb = q_learning_jammer(sniffed_data, strategy="UCB", c=2)

    print(f"Boltzmann Success Rate: {success_boltzmann:.2f}%")
    print(f"ε-greedy Success Rate: {success_egreedy:.2f}%")
    print(f"UCB Success Rate: {success_ucb:.2f}%")

    # Plot success per time slot and cumulative average reward for each action selection strategy
    plot_success_by_slot(success_by_slot_boltzmann, "Boltzmann")
    plot_cumulative_avg_reward(avg_reward_boltzmann, "Boltzmann")
    plot_success_by_slot(success_by_slot_egreedy, "Epsilon-Greedy")
    plot_cumulative_avg_reward(avg_reward_egreedy, "Epsilon-Greedy")
    plot_success_by_slot(success_by_slot_ucb, "UCB")
    plot_cumulative_avg_reward(avg_reward_ucb, "UCB")


