from image import Image, Color
from model import Model
from shape import Point, Line, Triangle
from vector import Vector
import numpy as np
import cv2
from data_manager import IMUData
from collision import check_collision,resolve_collision

width = 512
height = 512
image = Image(width, height, Color(255, 255, 255, 255))

dt = 1/256
# Init z-buffer
zBuffer = [float('inf')] * width * height
# ====== OBJECT SPACE =====
# Load the model
floating_model = Model('data/headset.obj')
floor_model1 = Model('data/headset.obj')
floor_model2 = Model('data/headset.obj')
floor_model3 = Model('data/headset.obj')
floor_model4 = Model('data/headset.obj')
floor_model5 = Model('data/headset.obj')


floor = Model('data/floor.obj')

Models=[floor,floating_model, floor_model1, floor_model2, floor_model3,floor_model4,floor_model5]
# Normalize geometry for each model
for model in Models:
    model.normalizeGeometry()

imu_data = IMUData("../IMUData.csv")
# orientations = imu_data.compute_orientation()
orientations = [imu_data.compute_orientation(), imu_data.apply_gravity_based_tilt_correction()]


eye = [1, 1, 1]
center = [0, 0, 0]
up = [0, 1, 0]


def getViewMatrix(eye, center, up):
    # Convert to numpy arrays
    eye = np.array(eye, dtype=np.float32)
    center = np.array(center, dtype=np.float32)
    up = np.array(up, dtype=np.float32)

    z_c = (eye-center)/np.linalg.norm(eye-center)
    x_c = (np.cross(up , z_c))/np.linalg.norm(np.cross(up ,z_c))
    y_c = np.cross(z_c ,x_c)
	
    rotation = np.array([
        [x_c[0], x_c[1], x_c[2], 0],  # No change to x
        [y_c[0], y_c[1], y_c[2], 0],  # No change to y
        [z_c[0], z_c[1], z_c[2], 0], # Move the camera back by 5 units
        [0, 0, 0, 1]   # Homogeneous coordinate
    ])
	
    translation = np.array([
        [1, 0, 0, -eye[0]],  # No change to x
        [0, 1, 0, -eye[1]],  # No change to y
        [0, 0, 1, -eye[2]], # Move the camera back by 5 units
        [0, 0, 0, 1]   # Homogeneous coordinate
    ])
    return rotation @ translation
def viewTransform(V, M, p):
	return V @ M@ p

def getOrthographicProjection(x, y, z):
	# Convert vertex from world space to screen space
	# by dropping the z-coordinate (Orthographic projection)
	screenX = int((x+1.0)*width/2.0)
	screenY = int((y+1.0)*height/2.0)

	return screenX, screenY

def getVertexNormal(vertIndex, faceNormalsByVertex):
	# Compute vertex normals by averaging the normals of adjacent faces
	normal = Vector(0, 0, 0)
	for adjNormal in faceNormalsByVertex[vertIndex]:
		normal = normal + adjNormal

	return normal / len(faceNormalsByVertex[vertIndex])

def get_perspective_projection_matrix(fov_deg, aspect, near, far):
    fov_rad = np.radians(fov_deg)
    f = 1 / np.tan(fov_rad / 2)
    
    return [
        [f / aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
        [0, 0, -1, 0]
    ]
	
def perspectiveDivide(p_clip):
	x_clip,y_clip,z_clip,w_clip = p_clip
	return [x_clip/w_clip,y_clip/w_clip,z_clip/w_clip,w_clip]


def getPerspectiveProjection(p_camera, fov_deg=60,aspect=width/height,near=0.01,far=1000 ):
	P = get_perspective_projection_matrix(fov_deg, aspect, near,far)
	p_clip = P @ p_camera
	ndc = perspectiveDivide(p_clip)
	window = windowTransform(ndc)
	return window
def windowTransform(ndc):
    x_window = (width/2)*(ndc[0]+1)
    y_window = (height/2)*(ndc[1]+1)
    z_window = (1/2)*(ndc[2]+1)
    return int(x_window),int(y_window),z_window

def getPerspectiveSurface(V,M,n):
    MV = V@M
    normal_transform = np.linalg.inv(MV[:3,:3])
    normal_transform=np.transpose(normal_transform)
	
    n_array = np.array([n.x, n.y, n.z])  # Convert to NumPy array
    n_transformed = normal_transform @ n_array
	# Vector(*n_transformed).normalize()  # Convert back to Vector and normalize
    return Vector(*n_transformed).normalize()
def apply_friction(velocity):
    mass =1.0
    gravity =9.8
    friction_coeff = 0.001

    velocity = np.array(velocity)

    normal_force = mass * gravity

    friction_force = friction_coeff * normal_force

    # Friction is always opposite to the direction of velocity
    velocity_magnitude = np.linalg.norm(velocity)
    if velocity_magnitude > 0:
        # Friction force acts in the opposite direction of the velocity vector
        friction_direction = -velocity/ velocity_magnitude
        # Update the velocity with the frictional force (reduce it)
        friction_acceleration = friction_force / mass
        velocity_change = friction_direction * friction_acceleration * dt
        for i in range(3):
            velocity[i] += velocity_change[i]

        # If velocity is very small, set it to zero to stop the object
        if np.linalg.norm(velocity) < 0.01:
            velocity = np.array([0, 0, 0])
    
    return velocity
def calculate_bloom(frame_buffer):
    threshold = 240  # Adjust based on your lighting
    # Convert to grayscale, ignoring alpha
    gray = cv2.cvtColor(frame_buffer, cv2.COLOR_BGRA2GRAY)

    # Create a mask for bright areas
    mask = gray > threshold

    # Create bright pass image
    bright_pass = np.zeros_like(frame_buffer)
    bright_pass[mask] = frame_buffer[mask]

    blurred = cv2.GaussianBlur(bright_pass, (15, 15), 0)

    # distance_from_focus = abs(depth-focal_depth)
    # blur_radius = calculate_blur_radius(depth, focal_depth, focus_range, max_blur_radius)
    bloomed = cv2.addWeighted(frame_buffer, 1.0, blurred, 1.0, 0)  # Increase 2nd weight for more bloom
    bloomed = np.clip((bloomed / 255.0) ** 0.9 * 255, 0, 255).astype(np.uint8)
    return bloomed
for orientation in orientations:
    floor.trans = [-1.5,-2,-1.5]
    floor.scale =[3,1,3]

    floor_model1.trans =[-0.5,-1,0]
    floor_model1.scale = [0.35,0.35,0.35]
    floor_model1.velocity = [0.3, 0.0, 0.0]
    floor_model1.colour=[255,100,100]

    floor_model2.trans =[1,-1,-1]
    floor_model2.scale = [0.35,0.35,0.35]
    floor_model2.velocity = [0.05,0,0.8]
    floor_model2.colour=[100,100,255]

    floor_model3.trans =[0.81,-1,-0.2]
    floor_model3.scale = [0.35,0.35,0.35]
    floor_model3.velocity = [-0.3, 0.0, 0.0]
    floor_model3.colour=[255,100,255]

    floor_model4.trans =[-1,-1,0.8]
    floor_model4.scale = [0.35,0.35,0.35]
    floor_model4.velocity = [0.5, 0.0, -0.25]
    floor_model4.colour=[100,255,100]

    floor_model5.trans =[0.1,-1,-0.5]
    floor_model5.scale = [0.35,0.35,0.35]
    floor_model5.velocity = [-0.04, 0.0, 0.0]
    floor_model5.colour=[255,255,0]


    # ===== MODELLING TRANSFORM ======
    rotationMatrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    transformed_vertices = floating_model.get_transformed_vertices(rotationMatrix)
    M = floating_model.get_transformation_matrix(rotationMatrix)
    V = getViewMatrix(eye,center,up)
    timer = imu_data.time[0]
    for q in orientation:
        rotationMatrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
        timer +=0.004
        print(f'time {timer}')
        image.buffer[:] = b'\xFF' * len(image.buffer)  # Reset image to white
        zBuffer = [float('inf')] * width * height  # Reset Z-buffer
        for i in range(len(Models)):
            for j in range(i + 1, len(Models)):
                    if i != j:
                        if check_collision(Models[i], Models[j]):
                            resolve_collision(Models[i],Models[j])
        for i,object in enumerate(Models):
            if i == 1:
                rotationMatrix = imu_data.quaternion_to_rotation_matrix(q)
            else:
                rotationMatrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
            object.move()
            object.velocity = apply_friction(object.velocity)

            transformed_vertices = object.get_transformed_vertices(rotationMatrix)
            
            M = object.get_transformation_matrix(rotationMatrix)
            # Calculate face normals
            faceNormals = {}
            for face in object.faces:
                p0, p1, p2 = [object.vertices[i] for i in face]
                
                faceNormal = (p2-p0).cross(p1-p0).normalize()

                for i in face:
                    if not i in faceNormals:
                        faceNormals[i] = []

                    faceNormals[i].append(faceNormal)

            # Calculate vertex normals
            vertexNormals = []
            for vertIndex in range(len(object.vertices)):
                vertNorm = getVertexNormal(vertIndex, faceNormals)
                vertNorm = getPerspectiveSurface(V,M, vertNorm)
                vertexNormals.append(vertNorm)

            # Render the image iterating through faces
            for face in object.faces:
                p0, p1, p2 = [object.vertices[i] for i in face]
                n0, n1, n2 = [vertexNormals[i] for i in face]
                
                lightDir = Vector(-2, -2, -4).normalize()

                # Set to true if face should be culled
                cull = False

                # Transform vertices and calculate lighting intensity per vertex
                transformedPoints = []
                for p, n in zip([p0, p1, p2], [n0, n1, n2]):
                    # intensity = n * lightDir
                    p = [p.x,p.y,p.z,1]
                    p_camera = viewTransform(V, M, p)
                    lightDir4 = np.array([lightDir.x,lightDir.y,lightDir.z,0.0])
                    lightDir_camera = (V@ lightDir4)
                    lightDir_camera = Vector(lightDir_camera[0],lightDir_camera[1],lightDir_camera[2]).normalize()

                    intensity = n.dot(lightDir_camera)
                    # Intensity < 0 means light is shining through the back of the face
                    # In this case, don't draw the face at all ("back-face culling")
                    if intensity < 0:
                        cull = True # Back face culling is disabled in this version

                    x,y,z = getPerspectiveProjection(p_camera)
                    base_color = object.colour
                    r = max(0, min(255, int(base_color[0] * intensity)))
                    g = max(0, min(255, int(base_color[1] * intensity)))
                    b = max(0, min(255, int(base_color[2] * intensity)))
                    # screenX, screenY = getOrthographicProjection(p.x, p.y, p.z)
                    transformedPoints.append(Point(x, y, z, Color(r, g, b, 255)))

                if not cull:
                    Triangle(transformedPoints[0], transformedPoints[1], transformedPoints[2]).draw_faster(image, zBuffer)

        # Get the frame buffer as a NumPy array
        frame_buffer = image.getFrameBuffer()
        frame_buffer = calculate_bloom(frame_buffer)
        # Display the image
        cv2.imshow("Rendered Frame:", frame_buffer)
        if cv2.waitKey(1) & 0xFF == ord('q'):  # Exit on 'q' key press
            break
    cv2.destroyAllWindows()


# cv2.destroyAllWindows()