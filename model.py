""" Module for reading a .obj file into a stored model,
	retrieving vertices, faces, properties of that model.
	Written using only the Python standard library.
"""

from vector import Vector
import numpy as np

class Model(object):
	def __init__(self, file):
		self.vertices = []
		self.faces = []
		self.scale = [1, 1, 1]
		self.rot = [0, 0, 0]
		self.trans = [0,0, 0]
		self.velocity = [0,0,0]

		self.colour = [255,255,255]

		# self.previous_trans = np.array(self.trans)

		# Read in the file
		f = open(file, 'r')
		for line in f:
			if line.startswith('#'): continue
			segments = line.split()
			if not segments: continue

			# Vertices
			if segments[0] == 'v':
				vertex = Vector(*[float(i) for i in segments[1:4]])
				self.vertices.append(vertex)

			# Faces
			elif segments[0] == 'f':
				# Support models that have faces with more than 3 points
				# Parse the face as a triangle fan
				for i in range(2, len(segments)-1):
					corner1 = int(segments[1].split('/')[0])-1
					corner2 = int(segments[i].split('/')[0])-1
					corner3 = int(segments[i+1].split('/')[0])-1
					self.faces.append([corner1, corner2, corner3])

	def move(self, dt=1/256):
		for j in range(3):
			self.trans[j] += self.velocity[j] * dt
	def normalizeGeometry(self):
		maxCoords = [0, 0, 0]

		for vertex in self.vertices:
			maxCoords[0] = max(abs(vertex.x), maxCoords[0])
			maxCoords[1] = max(abs(vertex.y), maxCoords[1])
			maxCoords[2] = max(abs(vertex.z), maxCoords[2])

		s = 1/max(maxCoords)
		# s=1
		for vertex in self.vertices:
			vertex.x = vertex.x * s
			vertex.y = vertex.y * s
			vertex.z = vertex.z * s
	def euler_to_rotation(self, rotation):
		x,y,z = np.radians(rotation)

		Rx = self.rotation_matrix_x(x)
		Ry = self.rotation_matrix_y(y)
		Rz = self.rotation_matrix_z(z)

		return Rz @ (Ry @ Rx)
	# =============== Problem 1: Question 3 ====================
	def get_transformation_matrix(self, rotationMatrix):
		""" Compute the combined transformation matrix: Scale -> Rotate -> Translate """

		matrix = self.translation_matrix(*self.trans)  # Translate last
		
		R = rotationMatrix
		
		S = self.scaling_matrix(*self.scale)  # Scale first
		# ====rotation should be in radians =====
		# Rx = self.rotation_matrix_x(self.rot[0])  # Rotate around X axis
		# Ry = self.rotation_matrix_y(self.rot[1])  # Rotate around Y axis
		# Rz = self.rotation_matrix_z(self.rot[2])  # Rotate around Z axis
		# print(f'rotation {Rx}{Ry}{Rz}')
		T = self.translation_matrix(*self.trans)  # Translate last

		# print(self.rot[1])
		# T @ (Rz @ (Ry @ (Rx @ S)))
		return T @ (R @ S)  # Order: Scale → Rotate → Translate

	def get_transformed_vertices(self,rotationMatrix):
		""" Apply transformations to all vertices. """
		transform_matrix = self.get_transformation_matrix(rotationMatrix)
		transformed_vertices = []

		for vertex in self.vertices:
			world_vertex = np.array([vertex.x, vertex.y, vertex.z, 1])  # Convert to homogeneous coordinates
			transformed = transform_matrix @ world_vertex  # Apply transformation
			transformed_vertices.append(Vector(transformed[0], transformed[1], transformed[2]))

		return transformed_vertices
	 # ---------- Transformation Matrices ---------- #
	def translation_matrix(self, tx, ty, tz):
		return np.array([
			[1, 0, 0, tx],
			[0, 1, 0, ty],
			[0, 0, 1, tz],
			[0, 0, 0, 1]
		])

	def scaling_matrix(self, sx, sy, sz):
		return np.array([
			[sx, 0,  0,  0],
			[0, sy,  0,  0],
			[0,  0, sz,  0],
			[0,  0,  0,  1]
		])

	def rotation_matrix_x(self, angle):
		rad = np.radians(angle)
		return np.array([
			[1, 0,           0,          0],
			[0, np.cos(rad), -np.sin(rad), 0],
			[0, np.sin(rad), np.cos(rad),  0],
			[0, 0,           0,          1]
		])

	def rotation_matrix_y(self, angle):
		rad = np.radians(angle)
		return np.array([
			[np.cos(rad),  0, np.sin(rad), 0],
			[0,           1, 0,           0],
			[-np.sin(rad), 0, np.cos(rad), 0],
			[0,           0, 0,           1]
		])

	def rotation_matrix_z(self, angle):
		rad = np.radians(angle)
		return np.array([
			[np.cos(rad), -np.sin(rad), 0, 0],
			[np.sin(rad), np.cos(rad),  0, 0],
			[0,           0,           1, 0],
			[0,           0,           0, 1]
		])
	# ======= END OF PROBLEM 1: QUESTION 3 ========
