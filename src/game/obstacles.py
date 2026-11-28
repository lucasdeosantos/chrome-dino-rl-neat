from math import floor
from .physics import WORLD_WIDTH
from .config import DEFAULT_SCENARIO, BIRD_MIN_SPEED
from .hitbox import COLLISION_OFFSET_X, COLLISION_OFFSET_Y
from .hitbox import Rect
from .hitbox import translated_boxes
from .utils import round_up


BIRD_SPEED_OFFSET = 48.0
GAP_COEFFICIENT = 0.6
MAX_CACTUS_GROUP_SIZE = 3
MAX_GAP_FACTOR = 1.5
VARIANTS = {
    'small': {
        'width': 17, 
        'height': 35, 
        'positions': (105,),
        'group_speed': 240,
        'min_gap': 120,
        'boxes': ((0, 7, 5, 27), (4, 0, 6, 34), (10, 4, 7, 14)),
    },
    'large': {
        'width': 25, 
        'height': 50, 
        'positions': (90,),
        'group_speed': 420,
        'min_gap': 120,
        'boxes': ((0, 12, 7, 38), (8, 0, 7, 49), (13, 10, 10, 38)),
    },
    'bird': {
        'width': 46, 
        'height': 40, 
        'positions': (100, 75, 50),
        'group_speed': 999 * 60,
        'min_gap': 150,
        'boxes': ((15, 15, 16, 5), (18, 21, 24, 6), (2, 14, 4, 3), (6, 10, 4, 7), (10, 8, 6, 9)),
    },
}


class Obstacle:
    def __init__(self, id, x, y, width, height, gap=0, age_steps=0):
        self.id = id
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.gap = gap
        self.age_steps = age_steps
        self.following_created = False
        self.count = 1
        self.speed_offset = 0.0

    def get_hitbox(self):
        return Rect(self.x, self.y, self.width, self.height)

    def get_collision_boxes(self):
        return translated_boxes(self.boxes, self.x + COLLISION_OFFSET_X, self.y + COLLISION_OFFSET_Y)

    def update(self, speed):
        self.x -= floor(((speed + self.speed_offset) / 60 * 60 / 1000) * (1000 / 60))
        self.age_steps += 1


    def get_state(self):
        boxes = []
        for box in self.get_collision_boxes():
            boxes.append(box.to_dict())
        
        return {
            'id': self.id,
            'variant': self.variant,
            'x': self.x,
            'y': self.y,
            'count': self.count,
            'speed_offset': self.speed_offset,
            'gap': self.gap,
            'age_steps': self.age_steps,
            'kind': self.kind,
            'width': self.width,
            'height': self.height,
            'collision_boxes': boxes,
        }


class Cactus(Obstacle):
    def __init__(self, id, variant, x, y=None, count=1, gap=0, age_steps=0):
        data = VARIANTS[variant]
        if y is None:
            y = data['positions'][0]
        super().__init__(id, x, y, data['width'] * count, data['height'], gap, age_steps)
        self.kind = 'cactus'
        self.variant = variant
        self.count = count
        self.boxes = list(data['boxes'])
        
        if count > 1:
            x, y, _, height = self.boxes[1]
            self.boxes[1] = (x, y, self.width - self.boxes[0][2] - self.boxes[2][2], height)
            _, y, width, height = self.boxes[2]
            self.boxes[2] = (self.width - width, y, width, height)


class Bird(Obstacle):
    def __init__(self, id, x, y, speed_offset=0.0, gap=0, age_steps=0):
        data = VARIANTS['bird']
        super().__init__(id, x, y, data['width'], data['height'], gap, age_steps)
        self.kind = 'bird'
        self.variant = 'bird'
        self.speed_offset = speed_offset
        self.boxes = data['boxes']


class ObstacleGenerator:
    def __init__(self, rng, config, types, scenario=DEFAULT_SCENARIO):
        self.rng = rng
        self.config = config
        self.types = types
        self.scenario = scenario
        self.next_id = 0
        self.history = []

    def random_int(self, low, high):
        return floor(self.rng.random() * (high - low + 1)) + low

    def create(self, speed):
        candidates = [v for v in VARIANTS if ('bird' if v == 'bird' else 'cactus') in self.types]
        
        eligible = [v for v in candidates if v != 'bird' or self.scenario != 4 or speed >= BIRD_MIN_SPEED]
        if not eligible:
            return None

        while True:
            variant = candidates[self.random_int(0, len(candidates) - 1)]
            duplicate = len(eligible) > 1 and self.history[-2:] == [variant, variant]
            if variant in eligible and not duplicate:
                break
        
        data = VARIANTS[variant]
        
        count = self.random_int(1, MAX_CACTUS_GROUP_SIZE)
        if count > 1 and speed < data['group_speed']:
            count = 1
        
        y = data['positions'][0]
        offset = 0.0
        
        if variant == 'bird':
            y = data['positions'][self.random_int(0, len(data['positions']) - 1)]
            offset = BIRD_SPEED_OFFSET if self.rng.random() > 0.5 else -BIRD_SPEED_OFFSET
            obstacle = Bird(self.next_id, WORLD_WIDTH + data['width'], y, offset)
        else:
            obstacle = Cactus(self.next_id, variant, WORLD_WIDTH + data['width'], y, count)
        
        obstacle.gap = self.choose_gap(obstacle, speed)
        return obstacle

    def choose_gap(self, obstacle, speed):
        if self.config.gap_min is not None:
            low, high = self.config.gap_min, self.config.gap_max
        else:
            low = round_up(obstacle.width * (speed / 60) + VARIANTS[obstacle.variant]['min_gap'] * GAP_COEFFICIENT)
            high = round_up(low * MAX_GAP_FACTOR)
        
        return self.random_int(low, high)

    def advance(self, obstacles, speed):
        if obstacles:
            last = obstacles[-1]
            if (last.following_created or last.x + last.width <= 0 or last.x + last.width + last.gap >= WORLD_WIDTH):
                return []
        
        obstacle = self.create(speed)
        if obstacle is None:
            return []
        
        if obstacles:
            obstacles[-1].following_created = True
        
        self.next_id += 1
        self.history = (self.history + [obstacle.variant])[-2:]
        return [obstacle]
