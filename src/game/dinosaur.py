from .physics import GROUND_Y, DINO_X, SIMULATION_STEPS_PER_SECOND
from .physics import STANDING_WIDTH, STANDING_HEIGHT, DUCKING_WIDTH, DUCKING_HEIGHT
from .physics import DUCKING_HITBOX_OFFSET_Y, JUMP_INITIAL_VELOCITY_PER_STEP
from .physics import GRAVITY_PER_STEP, JUMP_CUTOFF_TOP_Y, JUMP_CUTOFF_VELOCITY
from .physics import MIN_JUMP_HEIGHT, SPEED_DROP_COEFFICIENT, SPEED
from .config import RUN, JUMP, DUCK
from .hitbox import COLLISION_OFFSET_X, COLLISION_OFFSET_Y
from .hitbox import Rect
from .hitbox import translated_boxes
from .utils import round_up


RUN_BOXES = ((22, 0, 17, 16), (1, 18, 30, 9), (10, 35, 14, 8), (1, 24, 29, 5), (5, 30, 21, 4), (9, 34, 15, 4))
DUCK_BOXES = ((1, 18, 55, 25),)


class Dinosaur:
    def __init__(self):
        self.y = GROUND_Y
        self._velocity_frame = 0.0
        self.ducking = False
        self.jumping = False
        self.reached_min_height = False
        self.speed_drop = False
        self.previous_action = RUN

    def get_velocity_y(self):
        return self._velocity_frame * SIMULATION_STEPS_PER_SECOND

    def is_grounded(self):
        return not self.jumping

    def get_hitbox(self):
        if self.ducking:
            return Rect(DINO_X, self.y - DUCKING_HITBOX_OFFSET_Y, DUCKING_WIDTH, DUCKING_HEIGHT)
        
        return Rect(DINO_X, self.y - STANDING_HEIGHT, STANDING_WIDTH, STANDING_HEIGHT)

    def get_sprite_box(self):
        width = STANDING_WIDTH
       
        if self.ducking:
            width = DUCKING_WIDTH
        
        return Rect(DINO_X, self.y - STANDING_HEIGHT, width, STANDING_HEIGHT)

    def get_collision_boxes(self):
        layout = RUN_BOXES
        
        if self.ducking:
            layout = DUCK_BOXES
        
        return translated_boxes(layout, DINO_X + COLLISION_OFFSET_X, self.y - STANDING_HEIGHT + COLLISION_OFFSET_Y)

    def end_jump(self):
        if self.reached_min_height and self._velocity_frame < JUMP_CUTOFF_VELOCITY:
            self._velocity_frame = JUMP_CUTOFF_VELOCITY

    def update(self, action, speed=SPEED):
        if action != self.previous_action:
            if self.previous_action == JUMP:
                self.end_jump()
            elif self.previous_action == DUCK:
                self.speed_drop = False
                self.ducking = False
            
            if action == JUMP and not self.jumping and not self.ducking:
                self._velocity_frame = JUMP_INITIAL_VELOCITY_PER_STEP - speed / SIMULATION_STEPS_PER_SECOND / 10
                self.jumping = True
                self.reached_min_height = False
                self.speed_drop = False
            elif action == DUCK:
                if self.jumping:
                    self.speed_drop = True
                    self._velocity_frame = 1
                else:
                    self.ducking = True
        
        self.previous_action = action
        
        if self.jumping:
            multiplier = SPEED_DROP_COEFFICIENT if self.speed_drop else 1
            self.y += round_up(self._velocity_frame * multiplier)
            self._velocity_frame += GRAVITY_PER_STEP
            
            if self.y < GROUND_Y - MIN_JUMP_HEIGHT or self.speed_drop:
                self.reached_min_height = True
            
            if self.y - STANDING_HEIGHT < JUMP_CUTOFF_TOP_Y or self.speed_drop:
                self.end_jump()
            
            if self.y > GROUND_Y:
                self.y = GROUND_Y
                self._velocity_frame = 0.0
                self.jumping = False
                self.ducking = False
                self.speed_drop = False

    def get_state(self):
        boxes = []
        for box in self.get_collision_boxes():
            boxes.append(box.to_dict())
        return {
            'y': self.y,
            'velocity_y': self.get_velocity_y(),
            'ducking': self.ducking,
            'grounded': self.is_grounded(),
            'previous_action': self.previous_action,
            'reached_min_height': self.reached_min_height,
            'speed_drop': self.speed_drop,
            'hitbox': self.get_hitbox().to_dict(),
            'sprite_box': self.get_sprite_box().to_dict(),
            'collision_boxes': boxes,
        }
