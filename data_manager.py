import pandas as pd
import numpy as np


# ====== PROBLEM 2, QUESTION 1 ===============
class IMUData:
    def __init__(self, file_path):
        # Load dataset
        self.df = pd.read_csv(file_path)
        
        
        # Clean up column names by removing extra spaces
        self.df.columns = self.df.columns.str.strip()
        # Convert rotational rate (gyroscope) to radians/sec
        self.df[['gyroscope.X', 'gyroscope.Y', 'gyroscope.Z']] = np.radians(self.df[['gyroscope.X', 'gyroscope.Y', 'gyroscope.Z']])
        
        # Group the data
        self.gyroscope_data = self.df[['gyroscope.X', 'gyroscope.Y', 'gyroscope.Z']]
        self.accelerometer_data = self.df[['accelerometer.X', 'accelerometer.Y', 'accelerometer.Z']]
        self.magnetometer_data = self.df[['magnetometer.X', 'magnetometer.Y', 'magnetometer.Z']]
        self.time = self.df['time']

    def get_gyroscope_data(self):
        return self.gyroscope_data

    def get_accelerometer_data(self):
        return self.accelerometer_data

    def get_magnetometer_data(self):
        return self.magnetometer_data

    def get_time(self):
        return self.time
# =========================================================
# ========== PROBLEM 2: QUESTION 2 ==================
    def euler_to_quaternions(self, euler):
        # euler angle needs to be in radians
        roll, pitch ,yaw = euler

        # Order in which roations are applied (try XYZ)
        # Convert each Euler angle to a quaternion
        q_roll = self.angle_axis_to_quaternion(np.array([1, 0, 0]), roll)  # Rotation around x-axis
        q_pitch = self.angle_axis_to_quaternion(np.array([0, 1, 0]), pitch)  # Rotation around y-axis
        q_yaw = self.angle_axis_to_quaternion(np.array([0, 0, 1]), yaw)  # Rotation around z-axis
        
        # Combine the quaternions by multiplication (order matters!)
        q = self.quaternion_product(self.quaternion_product(q_yaw, q_pitch), q_roll)
        
        return q
    def quaternions_to_euler(self, q):
        q_w, q_x, q_y, q_z = q

        # Roll (X)
        roll = np.arctan2(2 * (q_w * q_x + q_y * q_z), 1 - 2 * (q_x**2 + q_y**2))
        
        # Pitch (Y)
        sin_p = 2 * (q_w * q_y - q_z * q_x)
        pitch = np.arcsin(np.clip(sin_p, -1.0, 1.0))  # Clipping to avoid invalid domain

        # Yaw (Z)
        yaw = np.arctan2(2 * (q_w * q_z + q_x * q_y), 1 - 2 * (q_y**2 + q_z**2))

        return np.array([roll, pitch, yaw])
    def quaternion_to_conjugate(self,q):
        w, x, y, z = q
        return np.array([w, -x, -y, -z])
       
    def quaternion_product(self, q1,q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2

        return np.array([w, x, y, z])

# ====================================================
# ============PROBLEM 3, QUESTION 1===================

    def quaternion_to_rotation_matrix(self,q):
        w, x, y, z = q
        return np.array([
            [1 - 2*y**2 - 2*z**2, 2*x*y - 2*w*z,     2*x*z + 2*w*y,0.0],
            [2*x*y + 2*w*z,     1 - 2*x**2 - 2*z**2, 2*y*z - 2*w*x,0.0],
            [2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x**2 - 2*y**2, 0.0],
            [0.0,0.0,0.0,1.0]
        ])

    def angle_axis_to_quaternion(self, axis, angle):
        """
        Convert an axis-angle representation to a quaternion.

        Parameters:
            axis (numpy.array): Axis of rotation.
            angle (float): Angle of rotation (in radians).

        Returns:
            numpy.array: Quaternion representing the rotation.
        """
        # Normalize axis
        axis = self.normalize(axis)
        half_angle = angle / 2
        return np.array([
            np.cos(half_angle),
            *(np.sin(half_angle) * axis)
        ])
    def compute_new_orientation(self, current_orientation, gyro_data, delta_t = 0.004):
        l = np.linalg.norm(gyro_data)

        # if the magnitude is 0 (no rotation)
        if l == 0:
            return current_orientation
        
        axis_of_rotation = (1/l) * gyro_data

        theta = l * delta_t

        delta_quaternion = self.angle_axis_to_quaternion(axis_of_rotation, theta)

        new_quaternion = self.quaternion_product(current_orientation,delta_quaternion)

        return new_quaternion

    def compute_orientation(self):
        # ======orientations are in quaternions ===========
        orientations = [[1,0,0,0]]
        gyroscope_data = self.get_gyroscope_data()
        for i  in range(0, len(self.get_gyroscope_data())):
            orientation_prev = orientations[-1]
            gyro_data_radians = gyroscope_data.iloc[i]
            orientations.append(self.compute_new_orientation(orientation_prev, gyro_data_radians))
        return orientations
# ====================================================

# ============PROBLEM 3, QUESTION 2===================
    def normalize(self, v):
        return v / np.linalg.norm(v)
       
    def rotate_vector_by_quaternion(self,v, q):
        q_conj = self.quaternion_to_conjugate(q)
        v_quat = np.array([0, *v])
        return self.quaternion_product(
            self.quaternion_product(q, v_quat),
            q_conj
        )[1:]

    def complementary_filter(self,gyro, accel, mag,q, dt, alpha):
        """
        Apply a complementary filter to fuse gyroscope and accelerometer angles.
        
        Parameters:
            gyro_angle (float): Angle from the gyroscope (in radians).
            accel_angle (float): Angle from the accelerometer (in radians).
            dt (float): Time step (seconds).
            alpha (float): Weighting factor for gyroscope and accelerometer data (default: 0.98).
            
        Returns:
            float: Fused angle (in radians).
        """
        # === Step 1: Integrate gyroscope ===
        angle = np.linalg.norm(gyro * dt)
        if angle > 0:
            axis = self.normalize(gyro)
            delta_q = self.angle_axis_to_quaternion(axis, angle)
            q_gyro = self.quaternion_product(q, delta_q)
        else:
            q_gyro = q


        up_vector = np.array([0, 0,1])
        accel_n = self.normalize(accel)
        if np.allclose(accel_n, up_vector):
            q_accel = np.array([1, 0, 0, 0])  # no rotation
        else:
            tilt_axis = self.normalize(np.cross(up_vector, accel_n))
            tilt_angle_phi = np.arccos(np.clip(np.dot(up_vector, accel_n), -1.0, 1.0))
            q_accel = self.angle_axis_to_quaternion(tilt_axis, tilt_angle_phi)
    

        mag_n = self.normalize(mag)
        mag_level = self.rotate_vector_by_quaternion(mag_n, q_accel)

        heading = np.arctan2(mag_level[0], mag_level[2])  # yaw angle in radians
        q_yaw = self.angle_axis_to_quaternion(mag_n,-heading)

        q_acc_mag = self.quaternion_product(q_yaw, q_accel)

        q_fused = (1.0 - alpha) * q_gyro + alpha * q_acc_mag
        

        # NEXT STEP IS YAW CORRECTION WITH MAGNEMOMETER

        return self.normalize(q_fused)

    def apply_gravity_based_tilt_correction(self, dt=1/256, alpha=0.01):
        """
        Apply gravity-based tilt correction using accelerometer data and gyroscope measurements.

        Parameters:
            dt (float): Time step in seconds.
            alpha (float): Weighting factor for gyroscope and accelerometer data (default: 0.98).

        Returns:
            list: Corrected orientations (in quaternions) after tilt compensation.
        """
        # Assuming orientations is an array of quaternions from gyroscope-based orientation
        orientations = self.compute_orientation()  
        corrected_orientations = [[1,0,0,0]]
        accelerometer_data = self.get_accelerometer_data()
        gyroscope_data = self.get_gyroscope_data()
        magnetometer_data = self.get_magnetometer_data()

        # print(f"len accel: {len(accelerometer_data)}, len orientations: ")
        for i in range(1, len(accelerometer_data)+1):
            accel = accelerometer_data.iloc[i-1]
            gyro = gyroscope_data.iloc[i-1]
            mag = magnetometer_data.iloc[i-1]
            q_prev = orientations[i]
    
            q_new = self.complementary_filter(gyro, accel,mag, q_prev, dt, alpha)
            corrected_orientations.append(q_new)

        return corrected_orientations
 
# =====================================================

if __name__ == "__main__":
    # Example usage
    imu_data = IMUData('../IMUData.csv')
    
    # Access gyroscope data
    gyroscope_data = imu_data.get_gyroscope_data()
    print(len(gyroscope_data))
    # Access magnetometer data
    magnetometer_data = imu_data.get_magnetometer_data()
    # print(magnetometer_data.head())
    accelerometer_data = imu_data.get_accelerometer_data()

