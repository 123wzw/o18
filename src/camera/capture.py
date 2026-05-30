import cv2
import numpy as np
import threading
from queue import Queue
from typing import List, Tuple, Optional, Dict
import yaml
import time


class CameraCapture:
    def __init__(self, camera_id: int, width: int = 640, height: int = 480, fps: int = 30):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        
        self.cap = None
        self.running = False
        self.frame_queue = Queue(maxsize=5)
        self.thread = None
        
    def start(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
    def _capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                if not self.frame_queue.empty():
                    try:
                        self.frame_queue.get_nowait()
                    except:
                        pass
                
                self.frame_queue.put(frame)
            else:
                time.sleep(0.01)
    
    def get_frame(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        try:
            return self.frame_queue.get(timeout=timeout)
        except:
            return None
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
    
    def is_running(self) -> bool:
        return self.running and self.cap is not None and self.cap.isOpened()


class CameraArray:
    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        camera_config = self.config['camera']
        self.num_cameras = camera_config['num_cameras']
        self.image_width = camera_config['image_width']
        self.image_height = camera_config['image_height']
        self.fps = camera_config['fps']
        self.camera_ids = camera_config['camera_ids']
        
        self.cameras = {}
        self.camera_poses = self._generate_camera_poses()
        
    def _generate_camera_poses(self) -> List[np.ndarray]:
        poses = []
        for i in range(self.num_cameras):
            angle = 2 * np.pi * i / self.num_cameras
            radius = 2.0
            
            c2w = np.eye(4, dtype=np.float32)
            c2w[0, 3] = radius * np.cos(angle)
            c2w[1, 3] = radius * np.sin(angle)
            c2w[2, 3] = 1.0
            
            R = np.array([
                [np.cos(angle), 0, -np.sin(angle)],
                [0, 1, 0],
                [np.sin(angle), 0, np.cos(angle)]
            ], dtype=np.float32)
            
            c2w[:3, :3] = R
            poses.append(c2w)
        
        return poses
    
    def start_all(self):
        for cam_id in self.camera_ids:
            try:
                camera = CameraCapture(
                    cam_id, self.image_width, self.image_height, self.fps
                )
                camera.start()
                self.cameras[cam_id] = camera
                print(f"Camera {cam_id} started successfully")
            except Exception as e:
                print(f"Failed to start camera {cam_id}: {e}")
        
        time.sleep(1.0)
    
    def get_all_frames(self) -> Dict[int, np.ndarray]:
        frames = {}
        for cam_id, camera in self.cameras.items():
            frame = camera.get_frame()
            if frame is not None:
                frames[cam_id] = frame
        return frames
    
    def get_frame(self, cam_id: int) -> Optional[np.ndarray]:
        if cam_id in self.cameras:
            return self.cameras[cam_id].get_frame()
        return None
    
    def stop_all(self):
        for cam_id, camera in self.cameras.items():
            camera.stop()
            print(f"Camera {cam_id} stopped")
        self.cameras.clear()
    
    def get_pose(self, cam_idx: int) -> Optional[np.ndarray]:
        if 0 <= cam_idx < len(self.camera_poses):
            return self.camera_poses[cam_idx]
        return None
    
    def get_intrinsics(self) -> Tuple[float, int, int]:
        focal = self.image_width * 0.5
        return focal, self.image_height, self.image_width
    
    def is_running(self) -> bool:
        return len(self.cameras) > 0 and all(cam.is_running() for cam in self.cameras.values())


class DummyCameraArray:
    def __init__(self, num_cameras: int = 6, width: int = 640, height: int = 480):
        self.num_cameras = num_cameras
        self.width = width
        self.height = height
        self.camera_poses = self._generate_camera_poses()
        self.running = False
        
    def _generate_camera_poses(self) -> List[np.ndarray]:
        poses = []
        for i in range(self.num_cameras):
            angle = 2 * np.pi * i / self.num_cameras
            radius = 2.0
            
            c2w = np.eye(4, dtype=np.float32)
            c2w[0, 3] = radius * np.cos(angle)
            c2w[1, 3] = radius * np.sin(angle)
            c2w[2, 3] = 1.0
            
            R = np.array([
                [np.cos(angle), 0, -np.sin(angle)],
                [0, 1, 0],
                [np.sin(angle), 0, np.cos(angle)]
            ], dtype=np.float32)
            
            c2w[:3, :3] = R
            poses.append(c2w)
        
        return poses
    
    def start_all(self):
        self.running = True
        print("Dummy camera array started (simulation mode)")
    
    def get_all_frames(self) -> Dict[int, np.ndarray]:
        if not self.running:
            return {}
        
        frames = {}
        for i in range(self.num_cameras):
            frame = self._generate_dummy_frame(i)
            frames[i] = frame
        return frames
    
    def _generate_dummy_frame(self, cam_idx: int) -> np.ndarray:
        frame = np.ones((self.height, self.width, 3), dtype=np.uint8) * 200
        
        angle = 2 * np.pi * cam_idx / self.num_cameras
        center_x = int(self.width / 2 + 100 * np.cos(angle))
        center_y = int(self.height / 2 + 100 * np.sin(angle))
        
        color = [
            int(255 * np.cos(angle) * 0.5 + 128),
            int(255 * np.sin(angle) * 0.5 + 128),
            180
        ]
        
        cv2.circle(frame, (center_x, center_y), 50, color, -1)
        cv2.rectangle(frame, (self.width//4, self.height//4), 
                      (3*self.width//4, 3*self.height//4), (100, 100, 100), 2)
        
        return frame
    
    def stop_all(self):
        self.running = False
        print("Dummy camera array stopped")
    
    def get_pose(self, cam_idx: int) -> Optional[np.ndarray]:
        if 0 <= cam_idx < len(self.camera_poses):
            return self.camera_poses[cam_idx]
        return None
    
    def get_intrinsics(self) -> Tuple[float, int, int]:
        focal = self.width * 0.5
        return focal, self.height, self.width
    
    def is_running(self) -> bool:
        return self.running
