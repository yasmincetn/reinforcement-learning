import random
import pygame
import numpy as np

# Initialize pygame
pygame.init()


grid_size = 4
cell_size = 30
width = grid_size * cell_size
height = grid_size * cell_size
fps = 20

surface = pygame.display.set_mode((width, height))
pygame.display.set_caption('Simple Grid')


red = (255, 0, 0)
black = (0, 0, 0)
white = (255, 255, 255)
blue = (0, 0, 255)

agent = [3, 3]
cubic = [0, 0]


actions = [(0, 1), (0, -1), (-1, 0), (1, 0)]
# Define the environment
n_states = grid_size * grid_size
n_actions = len(actions)
# Initialize Q-tables for each state
q_table = np.zeros((n_states, n_actions))

# Define learning parameters
alpha = 0.1  # learning rate
gamma = 0.9  # discount factor
epsilon = 1.0 # exploration rate
epoch = 1000
start_state = (3, 3)

clock = pygame.time.Clock()

def choose_action(state):
    if np.random.uniform(0, 1) < epsilon:
        return random.randint(0, n_actions - 1)
    else:
        return np.argmax(q_table[state])

def update(state, reward, action, next_state):
    predict = q_table[state, action]
    target = reward + gamma * np.max(q_table[next_state])
    q_table[state, action] = q_table[state, action] + alpha * (target - predict)

def drawGrid():
    for i in range(0, width, cell_size):
        for j in range(0, height, cell_size):
            rectangle = pygame.Rect(i, j, cell_size, cell_size)
            pygame.draw.rect(surface, black, rectangle, 1)

def take_action(state, action):
    x, y = state
    if action == 0 and x > 0:  # up
        x -= 1
    elif action == 1 and x < grid_size - 1:  # down
        x += 1
    elif action == 2 and y > 0:  # left
        y -= 1
    elif action == 3 and y < grid_size - 1:  # right
        y += 1
    return (x, y)

def environment_path(agent):
    if agent[0] == 1 and agent[1] == 3:
        return 10
    elif agent[0] == 2 and agent[1] == 3:
        return 10
    elif agent[0] == 0 and agent[1] == 3:
        return 10
    elif agent[0] == 0 and agent[1] == 2:
        return 10
    elif agent[0] == 0 and agent[1] == 1:
        return 10
    elif agent[0] == 1 and agent[1] == 1:
        return 10
    else:
        return -1

def drawAgent():
    agent_rect = pygame.Rect(agent[1] * cell_size, agent[0] * cell_size, cell_size, cell_size)
    pygame.draw.rect(surface, blue, agent_rect)

def drawRedSquare():
    red_square = pygame.Rect(cubic[1] * cell_size, cubic[0] * cell_size, cell_size, cell_size)
    pygame.draw.rect(surface, red, red_square)

def get_state(position):
    return position[0] * grid_size + position[1]

# Game Loop
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    state = get_state(agent)
    action_index = choose_action(state)
    next_state_position = take_action(agent, action_index)
    reward = environment_path(next_state_position)
    next_state = get_state(next_state_position)
    update(state, reward, action_index, next_state)
    agent = next_state_position  # Update agent position

    surface.fill(white)
    drawGrid()
    drawRedSquare()
    drawAgent()
    pygame.display.flip()
    clock.tick(fps)

pygame.quit()

print(q_table)
