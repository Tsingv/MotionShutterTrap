import gphoto2 as gp
import cv2
import numpy as np
import os
import time
import tkinter as tk
from tkinter import ttk, messagebox

# --- 相机处理逻辑 ---

def clear_mac_usb_processes():
    os.system("killall -9 ptpcamerad 2>/dev/null") 
    time.sleep(1)

def drain_camera_events(camera, timeout=1):
    try:
        while True:
            event_type, event_data = camera.wait_for_event(timeout)
            if event_type == gp.GP_EVENT_TIMEOUT: break
    except: pass

def get_preview_image(camera, rotation_code):
    try:
        camera_file = camera.capture_preview()
        file_data = camera_file.get_data_and_size()
        data = np.frombuffer(file_data, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if rotation_code == 1: image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif rotation_code == 2: image = cv2.rotate(image, cv2.ROTATE_180)
        elif rotation_code == 3: image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return image
    except: return None

# --- UI 与 应用逻辑 ---

class MotionApp:
    def __init__(self, root, camera):
        self.root = root
        self.camera = camera
        self.root.title("Sony Motion Control Panel")
        self.root.geometry("650x700")
        
        self.roi_configs = []
        self.rotation_state = 0
        self.is_adding_roi = False
        self.pending_roi = None    # 新增：等待处理的 ROI 区域
        self.temp_roi_start = None 
        self.temp_roi_end = None   
        self.need_resize = True
        self.preview_window_name = "Camera Preview"
        
        self.setup_ui()
        self.init_preview_window()
        self.loop()

    def init_preview_window(self):
        cv2.destroyAllWindows()
        cv2.namedWindow(self.preview_window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setWindowProperty(self.preview_window_name, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(self.preview_window_name, self.on_mouse)
        self.need_resize = True

    def on_mouse(self, event, x, y, flags, param):
        """处理自定义框选鼠标事件"""
        if self.is_adding_roi:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.temp_roi_start = (x, y)
                self.temp_roi_end = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
                self.temp_roi_end = (x, y)
            elif event == cv2.EVENT_LBUTTONUP:
                if self.temp_roi_start:
                    x1, y1 = self.temp_roi_start
                    x2, y2 = x, y
                    # 规范化：无论怎么拉，都转换为左上和宽高
                    nx, ny = min(x1, x2), min(y1, y2)
                    nw, nh = abs(x1 - x2), abs(y1 - y2)
                    
                    if nw > 10 and nh > 10:
                        self.pending_roi = (nx, ny, nw, nh)
                    
                    self.is_adding_roi = False
                    self.temp_roi_start = None
                    self.temp_roi_end = None

    def add_roi_to_config(self, x, y, w, h):
        """采集背景并添加 ROI 配置"""
        print(f">>> 正在分析区域背景: x={x}, y={y}, w={w}, h={h}")
        samples = []
        for _ in range(5):
            tmp = get_preview_image(self.camera, self.rotation_state)
            if tmp is not None:
                # 裁剪并灰度化
                roi_crop = tmp[y:y+h, x:x+w]
                if roi_crop.size > 0:
                    gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY)
                    samples.append(cv2.GaussianBlur(gray, (21, 21), 0))
            time.sleep(0.05)
        
        if samples:
            self.roi_configs.append({
                'rect': (x, y, w, h),
                'bg': np.mean(samples, axis=0).astype(np.float32),
                'threshold': 25, 'sensitivity': 0.05
            })
            self.refresh_roi_ui()

    def setup_ui(self):
        ctrl_frame = ttk.LabelFrame(self.root, text="全局控制", padding=10)
        ctrl_frame.pack(fill="x", padx=10, pady=5)
        
        ttk.Button(ctrl_frame, text="左旋 90°", command=lambda: self.rotate(-1)).pack(side="left", padx=5)
        ttk.Button(ctrl_frame, text="右旋 90°", command=lambda: self.rotate(1)).pack(side="left", padx=5)
        ttk.Button(ctrl_frame, text="添加监控区域", command=self.trigger_add_roi).pack(side="left", padx=5)
        
        self.learn_speed_var = tk.DoubleVar(value=10)
        ttk.Label(ctrl_frame, text="背景更新速度:").pack(side="left", padx=5)
        ttk.Scale(ctrl_frame, from_=0, to=100, variable=self.learn_speed_var).pack(side="left", fill="x", expand=True)

        self.list_container = ttk.LabelFrame(self.root, text="监控区域配置 (平铺列表)", padding=10)
        self.list_container.pack(fill="both", expand=True, padx=10, pady=5)
        
        self.list_canvas = tk.Canvas(self.list_container)
        self.scrollbar = ttk.Scrollbar(self.list_container, orient="vertical", command=self.list_canvas.yview)
        self.roi_list_frame = ttk.Frame(self.list_canvas)

        self.roi_list_frame.bind("<Configure>", lambda e: self.list_canvas.configure(scrollregion=self.list_canvas.bbox("all")))
        self.list_canvas.create_window((0, 0), window=self.roi_list_frame, anchor="nw")
        self.list_canvas.configure(yscrollcommand=self.scrollbar.set)

        self.list_canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

    def rotate(self, dir):
        if self.roi_configs:
            if not messagebox.askyesno("确认旋转", "旋转画面将清空所有已配置的监控区域，是否继续？"):
                return
        self.rotation_state = (self.rotation_state + dir) % 4
        self.roi_configs = []
        self.init_preview_window()
        self.refresh_roi_ui()

    def trigger_add_roi(self):
        self.is_adding_roi = True
        print(">>> 模式切换：请在预览窗口点击并拖动来框选区域")

    def refresh_roi_ui(self):
        for widget in self.roi_list_frame.winfo_children():
            widget.destroy()
        
        for i, config in enumerate(self.roi_configs):
            f = ttk.LabelFrame(self.roi_list_frame, text=f"区域 ROI #{i}", padding=5)
            f.pack(fill="x", padx=5, pady=5)

            row1 = ttk.Frame(f)
            row1.pack(fill="x")
            ttk.Label(row1, text=f"检测阈值: {int(config['threshold'])}").pack(side="left")
            t_scale = ttk.Scale(row1, from_=0, to=255, value=config['threshold'], 
                                command=lambda v, idx=i: self.set_param(idx, 'threshold', v))
            t_scale.pack(side="left", fill="x", expand=True, padx=10)

            row2 = ttk.Frame(f)
            row2.pack(fill="x")
            ttk.Label(row2, text=f"灵敏度: {int(config['sensitivity']*100)}%").pack(side="left")
            s_scale = ttk.Scale(row2, from_=0, to=100, value=config['sensitivity']*100,
                                command=lambda v, idx=i: self.set_param(idx, 'sensitivity', v))
            s_scale.pack(side="left", fill="x", expand=True, padx=10)

            ttk.Button(f, text="移除此区域", command=lambda idx=i: self.remove_roi(idx)).pack(anchor="e")

    def set_param(self, idx, key, val):
        if idx < len(self.roi_configs):
            v = float(val)
            self.roi_configs[idx][key] = v/100.0 if key == 'sensitivity' else int(v)

    def remove_roi(self, idx):
        if idx < len(self.roi_configs):
            self.roi_configs.pop(idx)
            self.refresh_roi_ui()

    def loop(self):
        """主循环：处理预览、检测与 UI 同步"""
        # 处理待添加的 ROI（在主循环中处理以确保线程安全）
        if self.pending_roi:
            self.add_roi_to_config(*self.pending_roi)
            self.pending_roi = None

        frame = get_preview_image(self.camera, self.rotation_state)
        
        if frame is not None:
            if self.need_resize:
                h, w = frame.shape[:2]
                cv2.resizeWindow(self.preview_window_name, w, h)
                self.need_resize = False

            display_frame = frame.copy()
            triggered = False
            lr = self.learn_speed_var.get() / 1000.0

            # 绘制已有的 ROI
            for i, config in enumerate(self.roi_configs):
                x, y, w, h = config['rect']
                roi_gray = cv2.GaussianBlur(cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY), (21, 21), 0)
                
                delta = cv2.absdiff(cv2.convertScaleAbs(config['bg']), roi_gray)
                _, thresh = cv2.threshold(delta, config['threshold'], 255, cv2.THRESH_BINARY)
                change = np.sum(thresh == 255) / (w * h)

                is_m = change > config['sensitivity']
                if not is_m and lr > 0:
                    cv2.accumulateWeighted(roi_gray.astype(np.float32), config['bg'], lr)
                
                color = (0, 0, 255) if is_m else (0, 255, 0)
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(display_frame, f"ROI {i}: {change:.1%}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                if is_m: triggered = True

            # 如果正在框选，绘制临时框
            if self.is_adding_roi and self.temp_roi_start and self.temp_roi_end:
                x1, y1 = self.temp_roi_start
                x2, y2 = self.temp_roi_end
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

            cv2.imshow(self.preview_window_name, display_frame)
            
            if triggered:
                try:
                    self.camera.trigger_capture()
                    drain_camera_events(self.camera, 1)
                except: pass

        key = cv2.waitKey(1) & 0xFF
        if key == 17: # Ctrl+Q
            self.root.quit()
        self.root.after(10, self.loop)

    def on_close(self):
        cv2.destroyAllWindows()
        self.root.destroy()

if __name__ == "__main__":
    clear_mac_usb_processes()
    cam = gp.Camera()
    try:
        cam.init()
        root = tk.Tk()
        app = MotionApp(root, cam)
        root.protocol("WM_DELETE_WINDOW", app.on_close)
        root.mainloop()
        cam.exit()
    except Exception as e:
        print(f"初始化失败: {e}")
