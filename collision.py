import numpy as np
from model import Model

def check_collision(obj1, obj2, radius=0.1):
    """ Check for collision between two objects using spherical bounding regions. """
    distance = np.linalg.norm(np.array(obj1.trans) - np.array(obj2.trans))
    # print(f"distance: {distance}")
    # Scale radius according to the objects' sizes
    # scaled_radius = radius *10* max(obj1.scale[0], obj1.scale[1], obj1.scale[2],obj2.scale[0], obj2.scale[1], obj2.scale[2])
    scaled_radius_1 = get_collision_radius(obj1)
    scaled_radius_2 = get_collision_radius(obj2)
    # print(f'object 1 scale: {obj1.scale}')
    # print(f'object 2 scale: {obj2.scale}')
    # print(f'distance: {distance}')
    # print(f'scaled_radius: {scaled_radius_1+scaled_radius_2}')
    return distance <  (scaled_radius_1 + scaled_radius_2)
def get_collision_radius(obj,radius=0.1):
    scaled_radius = radius * 4.2* max(obj.scale[0], obj.scale[1], obj.scale[2])
    return scaled_radius

 
def resolve_collision(obj1, obj2, dt=0.01):
        """ Handle the collision by reversing velocities and applying small steps to move apart. """
        print("Collision detected!")
        # print(f"Object 1 position before collision: {obj1.trans}")
        # print(f"Object 2 position before collision: {obj2.trans}")
		

        # normal vector from object1 to object2
        n= np.array(obj2.trans) - np.array(obj1.trans)
        n /= np.linalg.norm(n)
        
        # reflect only if the object is moving towards the other
        if np.dot(obj1.velocity,n)<0:
            print("heading away")
            pass
        else:
            # reflect object1 velocity
            obj1.velocity = obj1.velocity -2 * np.dot(obj1.velocity,n)*n

        # reflect object2 velocity (opposite normal)
        n_2 = -n

        if np.dot(obj2.velocity,n_2)<0:
            pass
        else:
            obj2.velocity = obj2.velocity -2 * np.dot(obj2.velocity,n_2)*n_2

        # print(f"Object 1 position after collision: {obj1.trans}")
        # print(f"Object 2 position after collision: {obj2.trans}")

