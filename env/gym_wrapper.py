from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw
from collections import deque

from .game import Garden

FRAME_SIZE = (160, 80)

class FrameSkip(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        total_reward = 0.0

        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = (
                self.env.step(action)
            )

            total_reward += reward

            if terminated or truncated:
                break

        return obs, total_reward, terminated, truncated, info

class FrameStack(gym.Wrapper):
    def __init__(self, env, stack_size=4):
        super().__init__(env)
        self.stack_size = stack_size
        self.frames = deque(maxlen=stack_size)

        space = env.observation_space

        self.observation_space = gym.spaces.Box(
            low=np.concatenate([space.low] * stack_size, axis=0),
            high=np.concatenate([space.high] * stack_size, axis=0),
            dtype=space.dtype,
        )

    def _get_obs(self):
        return np.concatenate(self.frames, axis=0)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()

        for _ in range(self.stack_size):
            self.frames.append(obs.copy())

        return self._get_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        self.frames.append(obs.copy())

        return self._get_obs(), reward, terminated, truncated, info

class RobotAlienGarden(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, render_mode=None):
        self.game = Garden()
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(101)
        self.observation_space = gym.spaces.Box(0, 255, (3, 80, 160), dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game.reset(seed if seed is not None else int(self.np_random.integers(2**32)))
        return self._observation(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Action outside Discrete(101)")
        reward, done = self.game.step(action if self.game.legal()[action] else 0)
        return self._observation(), reward, done, False, {}

    def _observation(self):
        return self.render().transpose(2, 0, 1).copy()

    def render(self):
        return np.asarray(self._frame(), dtype=np.uint8)

    ASSETS = Path(__file__).parent / 'textures'
    BOARD = Image.open(ASSETS / 'field_5x5.png').convert('RGB').resize((320, 160), Image.Resampling.LANCZOS)
    SHEET = Image.open(ASSETS / 'sprites.png').convert('RGBA')
    SPRITES = []
    for quadrant in ((0, 0, 656, 599), (656, 0, 1312, 599),
                     (0, 599, 656, 1199), (656, 599, 1312, 1199)):
        sprite = SHEET.crop(quadrant)
        SPRITES.append(sprite.crop(sprite.getchannel('A').getbbox()).resize((24, 24), Image.Resampling.LANCZOS))

    def _frame(self, size=FRAME_SIZE):
        game = self.game
        image = self.BOARD.copy()
        draw = ImageDraw.Draw(image)
        for coin in range(game.coins):
            draw.ellipse((8 + coin*11, 3, 15 + coin*11, 10), fill='#ffe55d')
        draw.rectangle((130, 5, 130 + round(160*game.t/game.HORIZON), 9), fill='#52e9ef')
        for lane in range(5):
            y = 15 + lane*28
            for col in range(5):
                kind = int(game.plants[lane, col])
                if kind:
                    x = 49 + col*36
                    image.paste(self.SPRITES[kind-1], (x, y+2), self.SPRITES[kind-1])
                    if kind == 1:
                        width = round(22*(10-game.age[lane, col])/10)
                        draw.rectangle((x, y+25, x+width, y+26), fill='#ffe55d')
                    elif kind == 3:
                        width = round(22*game.potato_hp[lane, col]/3)
                        draw.rectangle((x, y+25, x+width, y+26), fill='#ffab48')
            for index, (_, pos, hp) in enumerate(z for z in game.zombies if z[0] == lane):
                x = 49 + (pos-1)*36 + index%3*3
                image.paste(self.SPRITES[3], (x, y+2), self.SPRITES[3])
                draw.rectangle((x, y+25, x+round(22*hp/max(game.zombie_hp)), y+26), fill='#ff63cb')
        return image.resize(size, Image.Resampling.LANCZOS)


