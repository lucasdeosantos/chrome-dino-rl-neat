from math import ceil
from random import Random
from .physics import SIMULATION_STEP_DURATION, SPEED, DINO_X, STANDING_WIDTH, STANDING_HEIGHT
from .config import DEFAULT_SCENARIO, CLEAR_STEPS, POINTS_PER_PIXEL, SCENARIO_4_ACCELERATION, SCENARIO_4_MAX_SPEED
from .config import GameConfig
from .hitbox import Rect
from .dinosaur import Dinosaur
from .obstacles import ObstacleGenerator
from .utils import round_up


class DinoGame:
    def __init__(self, scenario=DEFAULT_SCENARIO, seed=None, config=None):
        self.scenario = int(scenario)
        if config is None:
            config = GameConfig()
        
        self.config = config
        self._types = self.config.types_for(scenario)
        self.reset(seed)

    def reset(self, seed=None):
        if seed is None:
            seed = Random().getrandbits(64)
        
        self.seed = int(seed)
        self._rng = Random(self.seed)
        self.dinosaur = Dinosaur()
        self._generator = ObstacleGenerator(self._rng, self.config, self._types, self.scenario)
        self.obstacles = []
        self._steps = 0
        self._survived_steps = 0
        self._speed_frame = SPEED / 60
        self._distance = 0.0
        self._night_timer = 0.0
        self._night = False
        self._night_opacity = 0.0
        self._night_phase = 0
        self._night_motion = 0
        self.terminated = False
        return self.get_state()
    
    def get_speed(self):
        if self.scenario == 4:
            return self._speed_frame * 60
        
        return SPEED

    def get_points(self):
        return round_up(ceil(self._distance) * POINTS_PER_PIXEL)

    def update(self, action):
        if self.terminated:
            return
        
        speed = self.get_speed()
        self.dinosaur.update(int(action), speed)
        
        for obstacle in self.obstacles:
            obstacle.update(speed)
        
        self.obstacles = [o for o in self.obstacles if o.x + o.width > 0]
        
        if self._night and self._night_opacity == 0:
            self._night_phase = (self._night_phase + 1) % 7
        
        if self._night and self._night_opacity < 1:
            self._night_opacity += 0.035
        elif self._night_opacity > 0:
            self._night_opacity -= 0.035
        
        self._night_opacity = max(0.0, self._night_opacity)
        if self._night_opacity > 0:
            self._night_motion += 1
        
        self._steps += 1
        
        if self._steps > CLEAR_STEPS:
            self.obstacles.extend(self._generator.advance(self.obstacles, speed))
        
        self.terminated = self.has_collision()
        if not self.terminated:
            self._distance += (speed / 60) * (1000 / 60) / (1000 / 60)
            if self.scenario == 4 and self._speed_frame < SCENARIO_4_MAX_SPEED / 60:
                self._speed_frame += SCENARIO_4_ACCELERATION / 3600
            self._survived_steps += 1
        
        if self._night_timer > 12000:
            self._night_timer = 0.0
            self._night = False
        elif self._night_timer:
            self._night_timer += 1000 / 60
        elif self.get_points() > 0 and self.get_points() % 700 == 0:
            self._night = True
            self._night_timer += 1000 / 60

    def has_collision(self):
        if not self.obstacles:
            return False
        
        obstacle = self.obstacles[0]
        outer_dino = Rect(DINO_X + 1, self.dinosaur.y - STANDING_HEIGHT + 1, STANDING_WIDTH - 2, STANDING_HEIGHT - 2)
        outer_obstacle = Rect(obstacle.x + 1, obstacle.y + 1, obstacle.width - 2, obstacle.height - 2)
        if not outer_dino.intersects(outer_obstacle):
            return False
        
        return any(a.intersects(b) for a in self.dinosaur.get_collision_boxes()for b in obstacle.get_collision_boxes())
        

    def get_state(self):
        obstacles = []
        for obstacle in self.obstacles:
            obstacles.append(obstacle.get_state())
        
        obstacles.sort(key=obstacle_x)

        return {
            'seed': self.seed,
            'scenario': self.scenario,
            'timestep': SIMULATION_STEP_DURATION,
            'speed': self.get_speed(),
            'dinosaur': self.dinosaur.get_state(),
            'obstacles': obstacles,
            'score': { 'points': self.get_points(), },
            'scene': {'steps': self._steps, 'offset': self._distance,
                      'night': self._night, 'night_opacity': self._night_opacity,
                      'night_phase': self._night_phase, 'night_motion': self._night_motion},
            'terminated': self.terminated,
        }


def obstacle_x(obstacle):
    return obstacle['x']
