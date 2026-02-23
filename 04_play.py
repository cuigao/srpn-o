from play_inference_v3 import PlayInferenceV3
from constant import KEYSET_CURR
from kbsim import KeyboardEventSimulator
import torch
import numpy as np
import cv2
import mss
import pyautogui
import time
import os
import sys
import threading
from queue import Queue
from concurrent.futures import ThreadPoolExecutor

class ScreenRecorder:
    def __init__(self, output_dir="screenshots", max_workers=4, buffer_size=100, on_grab=None):
        """
        屏幕录制器
        
        Args:
            output_dir: 输出目录
            max_workers: 保存线程数
            buffer_size: 帧缓冲队列大小
        """
        self.output_dir = output_dir
        self.frame_queue = Queue(maxsize=buffer_size)
        self.is_recording = False
        self.frame_count = 0
        
        self.on_grab = on_grab
        
        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 创建线程池
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        
    def capture_frames(self, region=None, fps_limit=30, no_save=False):
        """捕获帧并放入队列"""
        with mss.mss() as sct:
            # 设置捕获区域
            if region:
                monitor = region
            else:
                monitor = sct.monitors[1]  # 主显示器
            
            frame_interval = 1.0 / fps_limit if fps_limit > 0 else 0
            
            while self.is_recording:
                frame_start = time.time()
                
                # 捕获屏幕
                screenshot = sct.grab(monitor)

                # 生成帧号
                frame_num = self.frame_count
                self.frame_count += 1                
                
                if self.on_grab:
                    self.on_grab(frame_num, screenshot)
                
                # 放入队列（非阻塞）
                if not no_save:
                    if not self.frame_queue.full():
                        self.frame_queue.put((frame_num, screenshot))
                    else:
                        print("队列已满，丢弃帧")
                
                # 控制帧率
                elapsed = time.time() - frame_start
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
    
    def save_frame(self, frame_num, screenshot):
        """保存单帧到磁盘"""
        try:
            # 转换为numpy数组
            img = np.array(screenshot)
            
            # 生成文件名
            filename = f"{self.output_dir}/frame_{frame_num:08d}.png"
            
            # 保存为PNG（使用cv2.imwrite）
            # cv2默认保存为BGR，但PNG会正确保存颜色
            img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            success = cv2.imwrite(filename, img_bgr)
            
            if success:
                return filename
            else:
                print(f"保存失败: {filename}")
                return None
                
        except Exception as e:
            print(f"保存帧 {frame_num} 时出错: {e}")
            return None
    
    def save_worker(self):
        """保存工作线程"""
        while self.is_recording or not self.frame_queue.empty():
            try:
                # 从队列获取帧（超时1秒）
                frame_num, screenshot = self.frame_queue.get(timeout=1)
                
                # 提交保存任务到线程池
                future = self.executor.submit(self.save_frame, frame_num, screenshot)
                
                # 可选：处理完成后的回调
                future.add_done_callback(lambda f: self.on_frame_saved(f.result()))
                
                self.frame_queue.task_done()
                
            except Exception:
                continue
    
    def on_frame_saved(self, filename):
        """帧保存完成回调"""
        if filename:
            pass  # 可以在这里添加日志或其他处理
    
    def start(self, region=None, fps=30, no_save=False):
        """开始录制"""
        self.is_recording = True
        self.frame_count = 0
        
        # 启动捕获线程
        capture_thread = threading.Thread(
            target=self.capture_frames,
            args=(region, fps, no_save)
        )
        capture_thread.daemon = True
        capture_thread.start()
        
        # 启动保存线程
        save_thread = threading.Thread(target=self.save_worker)
        save_thread.daemon = True
        save_thread.start()
        
        print(f"开始录制，保存到: {self.output_dir}")
    
    def stop(self):
        """停止录制"""
        self.is_recording = False
        
        # 等待队列清空
        self.frame_queue.join()
        
        # 关闭线程池
        self.executor.shutdown(wait=True)
        
        print(f"录制停止。共保存 {self.frame_count} 帧")


# decode from class to keycode for keyboard
KEYMAP = [
    'a', 's', 'd', 'f', 'j', 'k', 'l', ';', 'g', 'h',
    'q', 'w', 'e', 'r', 'u', 'i', 'o', 'p', 't', 'y',
    'z', 'x', 'c', 'v', 'm', ',', '.', '/', 'b', 'n'
]

class KeyInst:
    RECENT_DEPTH = 4

    KST_IDLE = 0
    KST_PRESS = 1
    KST_HOLD = 2
    KST_RELEASE = 3

    def __init__(self, ikey, x, v = 0):
        # key code won't change
        self.ikey = ikey
        self.x = x
        self.v = v
        self.recent_x = []

        # states
        self.played = False
        self.pressing = -1
        self.state = KeyInst.KST_IDLE

        # visit
        self.visited = False
        self.lost = 0
        self.active = 1
    
    def feed(self, x):
        # already updated
        if self.visited:
            print("Repeat visit")
            return
        self.visited = True

        self.recent_x.append(x)
        self.x = x
        if len(self.recent_x) > KeyInst.RECENT_DEPTH:
            self.recent_x.pop(0)
        if len(self.recent_x) > 1:
            self.v = (self.recent_x[-1] - self.recent_x[0]) / (len(self.recent_x) - 1)

    def next_x(self):
        return self.x + self.v

    def play(self):
        if not self.played:
            self.played = True
            self.pressing = 2
            self.state = KeyInst.KST_PRESS
        elif self.pressing >= 0:
            self.pressing -= 1
            self.state = KeyInst.KST_HOLD if self.pressing >= 0 else KeyInst.KST_RELEASE
        else:
            self.state = KeyInst.KST_IDLE

        return self.state

class KeyTracker:
    def __init__(self, dist_thr):
        self.keys = []
        self.dist_thr = dist_thr

    def feed(self, x, ikey):
        # find nearest existing key in range
        key_inst = None
        for key in self.keys:
            if abs(x - key.next_x()) < self.dist_thr and key.ikey == ikey:
                key_inst = key
                break
        # create new key if not found
        if key_inst is None:
            key_inst = KeyInst(ikey, x)
            self.keys.append(key_inst)
        
        # update x for the instance
        key_inst.feed(x)
        return key_inst

    def begin(self):
        for key in self.keys:
            key.visited = False

    def end(self):
        for i in range(len(self.keys) - 1, -1, -1):
            key = self.keys[i]
            if not key.visited:
                key.lost += 1
                if key.lost > 5 or key.next_x() < -10:
                    self.keys.pop(i)
            else:
                key.active += 1
                key.lost = 0

class Player:
    def __init__(self, model, save_path, crop_region, on_keys):
        self.model_path = model
        self.save_path = save_path
        self.crop_region = crop_region
        self.on_keys = on_keys
        # 1. 初始化分类器
        
        # 选择设备
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {device}")
        
        self.classifier = PlayInferenceV3(
            model_path=self.model_path,
            keyset=KEYSET_CURR,
            device=device
        )
        
        self.kbs = KeyboardEventSimulator()
        self.kbs.press_key('a')
        self.kbs.release_key('a')
        
        self.key_tracker = KeyTracker(12)
        
        if save_path != None:
            self.save_fp = open(self.save_path, 'w')
        else:
            self.save_fp = None

    def play(self, frame_num, screenshot):
        img = np.array(screenshot)
        
        if self.crop_region != None:
            #print(img.shape)
            #print(self.crop_region[1],(self.crop_region[1] + self.crop_region[3]), self.crop_region[0],(self.crop_region[0] + self.crop_region[2]))
            img = img[self.crop_region[1]:(self.crop_region[1] + self.crop_region[3]), self.crop_region[0]:(self.crop_region[0] + self.crop_region[2])]
        
        img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    
        show_keys = []

        result = self.classifier.predict_single(img_bgr)

        # magic number to play at the right time
        PLAY_OFS = 15
        self.key_tracker.begin()
        for pred in result:
            x = pred['x']
            ikey = pred['class']
            key_inst = self.key_tracker.feed(x, ikey)
            if key_inst.x > 17 + PLAY_OFS and key_inst.x < 60 + PLAY_OFS:
                # should play
                st = key_inst.play()
                if st == KeyInst.KST_PRESS:
                    self.kbs.press_key(KEYMAP[key_inst.ikey])
                    show_keys.append(KEYSET_CURR[key_inst.ikey])
                elif st == KeyInst.KST_HOLD:
                    show_keys.append(KEYSET_CURR[key_inst.ikey])
                elif st == KeyInst.KST_RELEASE:
                    self.kbs.release_key(KEYMAP[key_inst.ikey])
        self.key_tracker.end()

        # show keys
        if self.on_keys:
            self.on_keys(show_keys)
        
        if len(show_keys) > 0:
            print(show_keys)

        # save result
        if self.save_fp:
            self.save_fp.write(f"{frame_num} {''.join(show_keys)} {result}\n")
            self.save_fp.flush()

def main():
    MODEL_PATH = "./save/20260210_234747/best_model_epoch115_x0.0000_f10.9974.pth"  # 替换为你的模型路径
    save_ss = False
    
    if len(sys.argv) > 1:
        MODEL_PATH = sys.argv[1]
    if len(sys.argv) > 2:
        save_ss = sys.argv[2].upper().startswith('T')

    print(f'模型文件：{MODEL_PATH}')
    print(f'保存截图：{save_ss}')

    windows = pyautogui.getWindowsWithTitle('交响乐之雨')
    print(f'找到{len(windows)}个窗口')
    if len(windows) > 0:
        w = windows[0]
        w.left = 0
        w.top = 0

    # Use crop as (360,0,240,240), and cap region (0, 487, 600, 240)
    save_path = "D:/temp/srplay/raw/output.txt" if save_ss else None
    player = Player(model=MODEL_PATH, save_path=save_path, crop_region=None, on_keys = None)

    recorder = ScreenRecorder(output_dir="D:/temp/srplay/raw", on_grab = player.play, max_workers=4)

    print("按 Enter 键开始...")
    input()

    # 开始录制全屏，30fps
    recorder.start(region={
        "left": 360,
        "top": 487,
        "width": 240,
        "height": 240
    },fps=60,no_save=not save_ss)
    
    # 等待用户输入停止
    print("按 Enter 键停止...")
    input()
    
    # 停止录制
    recorder.stop()
    
if __name__ == "__main__":
    main()

