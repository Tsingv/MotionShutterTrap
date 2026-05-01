import gphoto2 as gp
import cv2
import numpy as np
import os
import time
import json
import threading
import queue
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# --- 全局常量与清理 ---

CONFIG_FILE = "camera_configs.json"

def drain_camera_events(camera, timeout=1):
    try:
        while True:
            event_type, event_data = camera.wait_for_event(timeout)
            if event_type == gp.GP_EVENT_TIMEOUT: break
    except: pass

class MotionApp:
    def __init__(self, root, camera):
        self.root = root
        self.camera = camera
        self.root.title("Sony Professional Motion Control - Optimized")
        self.root.geometry("1100x750")
        
        # 线程安全锁与队列
        self.data_lock = threading.Lock()
        self.display_queue = queue.Queue(maxsize=1)
        
        # 核心数据状态
        self.serial_number = self.get_camera_serial()
        self.roi_configs = []
        self.rotation_state = 0 
        self.load_settings() 
        
        # 几何状态：用于坐标映射
        self.img_w, self.img_h = 1, 1  # 原始图像尺寸
        self.disp_w, self.disp_h = 1, 1 # 显示图像尺寸
        self.off_x, self.off_y = 0, 0 # 显示偏移
        
        # 交互状态
        self.running = True
        self.is_adding_roi = False
        self.temp_roi_start = None 
        self.temp_roi_end = None   
        
        # Canvas 对象 ID
        self.img_id = None
        
        self.setup_ui()
        
        # 启动后台相机线程
        self.camera_thread = threading.Thread(target=self.camera_worker, daemon=True)
        self.camera_thread.start()
        
        # UI 刷新定时器
        self.update_ui_loop()

    def get_camera_serial(self):
        try:
            config = self.camera.get_config()
            for path in ['serialnumber', 'deviceinfo']:
                try:
                    child = config.get_child_by_name(path)
                    return child.get_value()
                except: continue
            return "unknown_camera"
        except: return "generic_camera"

    def load_settings(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f:
                    data = json.load(f)
                    cam_data = data.get(self.serial_number, {})
                    self.rotation_state = cam_data.get('rotation', 0)
                    saved_rois = cam_data.get('rois', [])
                    for roi in saved_rois:
                        roi['bg'] = None 
                        roi['resample_requested'] = True
                        self.roi_configs.append(roi)
            except: pass

    def save_settings(self):
        with self.data_lock:
            data = {}
            if os.path.exists(CONFIG_FILE):
                try:
                    with open(CONFIG_FILE, 'r') as f: data = json.load(f)
                except: pass
            
            save_rois = []
            for roi in self.roi_configs:
                copy_roi = {k: v for k, v in roi.items() if k not in ['bg', 'resample_requested']}
                save_rois.append(copy_roi)
                
            data[self.serial_number] = {'rotation': self.rotation_state, 'rois': save_rois}
            with open(CONFIG_FILE, 'w') as f:
                json.dump(data, f, indent=4)

    # --- UI 界面 ---

    def setup_ui(self):
        self.paned = ttk.Panedwindow(self.root, orient="horizontal")
        self.paned.pack(fill="both", expand=True)

        self.video_frame = ttk.Frame(self.paned)
        self.paned.add(self.video_frame, weight=3)
        
        self.canvas = tk.Canvas(self.video_frame, bg="#1a1a1a", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        self.ctrl_panel = ttk.Frame(self.paned)
        self.paned.add(self.ctrl_panel, weight=1)

        btn_frame = ttk.LabelFrame(self.ctrl_panel, text="全局操作", padding=10)
        btn_frame.pack(fill="x", padx=10, pady=5)
        
        ttk.Button(btn_frame, text="旋转 ↺", command=lambda: self.rotate(1)).pack(side="left", padx=5)
        self.add_btn = ttk.Button(btn_frame, text="添加监控区域", command=self.toggle_add_mode)
        self.add_btn.pack(side="left", padx=5)
        
        self.learn_speed_var = tk.DoubleVar(value=10)
        ttk.Label(self.ctrl_panel, text="背景更新速度:").pack(padx=10, anchor="w", pady=(10,0))
        ttk.Scale(self.ctrl_panel, from_=0, to=100, variable=self.learn_speed_var).pack(fill="x", padx=10)

        # ROI 列表
        self.list_canvas = tk.Canvas(self.ctrl_panel)
        self.scrollbar = ttk.Scrollbar(self.ctrl_panel, orient="vertical", command=self.list_canvas.yview)
        self.roi_list_frame = ttk.Frame(self.list_canvas)
        self.roi_list_frame.bind("<Configure>", lambda e: self.list_canvas.configure(scrollregion=self.list_canvas.bbox("all")))
        self.list_canvas.create_window((0, 0), window=self.roi_list_frame, anchor="nw")
        self.list_canvas.configure(yscrollcommand=self.scrollbar.set)
        
        self.list_canvas.pack(side="left", fill="both", expand=True, padx=5)
        self.scrollbar.pack(side="right", fill="y")
        
        self.refresh_roi_ui()

    def refresh_roi_ui(self):
        """刷新右侧 ROI 列表 UI (仅在增删时调用)"""
        for widget in self.roi_list_frame.winfo_children(): widget.destroy()
        with self.data_lock:
            for i, config in enumerate(self.roi_configs):
                f = ttk.LabelFrame(self.roi_list_frame, text=f"ROI #{i}", padding=8)
                f.pack(fill="x", padx=5, pady=5)

                t_frame = ttk.Frame(f)
                t_frame.pack(fill="x")
                ttk.Label(t_frame, text=f"阈值: {int(config['threshold'])}").pack(side="left")
                t_sc = ttk.Scale(t_frame, from_=0, to=255, value=config['threshold'], 
                                 command=lambda v, idx=i: self.set_param(idx, 'threshold', v))
                t_sc.pack(side="left", fill="x", expand=True, padx=5)

                s_frame = ttk.Frame(f)
                s_frame.pack(fill="x")
                ttk.Label(s_frame, text=f"灵敏度: {int(config['sensitivity']*100)}%").pack(side="left")
                s_sc = ttk.Scale(s_frame, from_=0, to=100, value=config['sensitivity']*100,
                                 command=lambda v, idx=i: self.set_param(idx, 'sensitivity', v))
                s_sc.pack(side="left", fill="x", expand=True, padx=5)

                btn_row = ttk.Frame(f)
                btn_row.pack(fill="x", pady=2)
                ttk.Button(btn_row, text="重采样", width=8, command=lambda idx=i: self.request_resample(idx)).pack(side="left")
                ttk.Button(btn_row, text="删除", width=6, command=lambda idx=i: self.remove_roi(idx)).pack(side="right")

    def set_param(self, idx, key, val):
        with self.data_lock:
            if idx < len(self.roi_configs):
                v = float(val)
                self.roi_configs[idx][key] = v/100.0 if key == 'sensitivity' else int(v)
        # 仅在需要时保存
        if not hasattr(self, '_save_timer'):
            self._save_timer = self.root.after(2000, self.save_settings)

    def request_resample(self, idx):
        with self.data_lock:
            if idx < len(self.roi_configs):
                self.roi_configs[idx]['resample_requested'] = True

    def remove_roi(self, idx):
        with self.data_lock:
            if idx < len(self.roi_configs):
                self.roi_configs.pop(idx)
        self.refresh_roi_ui()
        self.save_settings()

    # --- 核心：坐标映射逻辑 ---

    def update_geometry(self, canvas_w, canvas_h, img_w, img_h):
        """计算图像在画布上的显示位置和缩放比例"""
        if canvas_w < 1 or canvas_h < 1: return
        self.img_w, self.img_h = img_w, img_h
        
        ratio = min(canvas_w / img_w, canvas_h / img_h)
        self.disp_w = int(img_w * ratio)
        self.disp_h = int(img_h * ratio)
        
        self.off_x = (canvas_w - self.disp_w) // 2
        self.off_y = (canvas_h - self.disp_h) // 2

    def norm_to_canvas(self, nx, ny, nw, nh):
        """图像归一化坐标 -> 画布物理坐标"""
        cx = self.off_x + nx * self.disp_w
        cy = self.off_y + ny * self.disp_h
        cw = nw * self.disp_w
        ch = nh * self.disp_h
        return cx, cy, cx + cw, cy + ch

    def canvas_to_norm(self, cx, cy):
        """画布物理坐标 -> 图像归一化坐标 (0-1)"""
        nx = (cx - self.off_x) / self.disp_w
        ny = (cy - self.off_y) / self.disp_h
        return max(0, min(1, nx)), max(0, min(1, ny))

    # --- 线程工作 ---

    def camera_worker(self):
        while self.running:
            frame_raw = self.get_frame_raw()
            if frame_raw is None:
                time.sleep(0.01)
                continue

            h, w = frame_raw.shape[:2]
            motion_any = False
            lr = self.learn_speed_var.get() / 1000.0
            roi_feedback = []
            
            with self.data_lock:
                for i, roi in enumerate(self.roi_configs):
                    nx, ny, nw, nh = roi['rect_norm']
                    px, py, pw, ph = int(nx*w), int(ny*h), int(nw*w), int(nh*h)
                    if pw <= 5 or ph <= 5: continue

                    roi_gray = cv2.GaussianBlur(cv2.cvtColor(frame_raw[py:py+ph, px:px+pw], cv2.COLOR_BGR2GRAY), (21,21), 0)

                    if roi.get('resample_requested') or roi.get('bg') is None or roi['bg'].shape != roi_gray.shape:
                        roi['bg'] = roi_gray.astype(np.float32)
                        roi['resample_requested'] = False

                    delta = cv2.absdiff(cv2.convertScaleAbs(roi['bg']), roi_gray)
                    _, thresh = cv2.threshold(delta, roi['threshold'], 255, cv2.THRESH_BINARY)
                    change = np.sum(thresh == 255) / (pw * ph)

                    is_m = change > roi['sensitivity']
                    if not is_m and lr > 0:
                        cv2.accumulateWeighted(roi_gray.astype(np.float32), roi['bg'], lr)
                    
                    if is_m: motion_any = True
                    roi_feedback.append({'norm': (nx, ny, nw, nh), 'change': change, 'triggered': is_m, 'id': i})

            try:
                if self.display_queue.full(): self.display_queue.get_nowait()
                self.display_queue.put({'frame': frame_raw, 'feedback': roi_feedback}, block=False)
            except: pass

            if motion_any:
                try:
                    self.camera.trigger_capture()
                    drain_camera_events(self.camera, 0.5)
                except: pass

    def get_frame_raw(self):
        try:
            camera_file = self.camera.capture_preview()
            data = np.frombuffer(camera_file.get_data_and_size(), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if self.rotation_state == 1: return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif self.rotation_state == 2: return cv2.rotate(img, cv2.ROTATE_180)
            elif self.rotation_state == 3: return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            return img
        except: return None

    # --- UI 刷新 (优化版) ---

    def update_ui_loop(self):
        try:
            data = self.display_queue.get_nowait()
            frame = data['frame']
            feedback = data['feedback']
            
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            ih, iw = frame.shape[:2]
            
            # 1. 更新几何映射
            self.update_geometry(cw, ch, iw, ih)
            
            # 2. 处理图像显示
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            img_pil = img_pil.resize((self.disp_w, self.disp_h), Image.Resampling.NEAREST)
            self.photo = ImageTk.PhotoImage(image=img_pil)
            
            if self.img_id is None:
                self.img_id = self.canvas.create_image(self.off_x, self.off_y, image=self.photo, anchor="nw", tags="img")
            else:
                self.canvas.itemconfig(self.img_id, image=self.photo)
                self.canvas.coords(self.img_id, self.off_x, self.off_y)

            # 3. 更新 ROI 绘制 (避免使用 delete("all"))
            self.canvas.delete("roi") # 只删除 ROI 标签
            for item in feedback:
                x1, y1, x2, y2 = self.norm_to_canvas(*item['norm'])
                color = "red" if item['triggered'] else "#00FF00"
                self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2, tags="roi")
                self.canvas.create_text(x1, y1-5, text=f"#{item['id']} {item['change']:.1%}", fill=color, anchor="sw", font=("Arial", 10, "bold"), tags="roi")

            # 4. 绘制拉框预览
            self.canvas.delete("temp_roi")
            if self.is_adding_roi and self.temp_roi_start and self.temp_roi_end:
                self.canvas.create_rectangle(self.temp_roi_start[0], self.temp_roi_start[1],
                                            self.temp_roi_end[0], self.temp_roi_end[1], outline="white", dash=(4,4), tags="temp_roi")
        except queue.Empty:
            pass

        self.root.after(16, self.update_ui_loop) # 约 60fps

    # --- 鼠标交互 (修正坐标) ---

    def toggle_add_mode(self):
        self.is_adding_roi = not self.is_adding_roi
        self.add_btn.config(text="停止添加" if self.is_adding_roi else "添加监控区域")

    def rotate(self, dir):
        if self.roi_configs and not messagebox.askyesno("确认", "旋转将清空配置，是否继续？"): return
        with self.data_lock:
            self.rotation_state = (self.rotation_state + dir) % 4
            self.roi_configs = []
        self.refresh_roi_ui()
        self.save_settings()

    def on_mouse_down(self, event):
        if self.is_adding_roi: self.temp_roi_start = (event.x, event.y)

    def on_mouse_move(self, event):
        if self.is_adding_roi and self.temp_roi_start: self.temp_roi_end = (event.x, event.y)

    def on_mouse_up(self, event):
        if self.is_adding_roi and self.temp_roi_start:
            # 使用修正后的 canvas_to_norm
            nx1, ny1 = self.canvas_to_norm(self.temp_roi_start[0], self.temp_roi_start[1])
            nx2, ny2 = self.canvas_to_norm(event.x, event.y)
            
            nx, ny = min(nx1, nx2), min(ny1, ny2)
            nw, nh = abs(nx1-nx2), abs(ny1-ny2)
            
            if nw > 0.01 and nh > 0.01:
                with self.data_lock:
                    self.roi_configs.append({'rect_norm': [nx, ny, nw, nh], 'threshold': 25, 'sensitivity': 0.05, 'bg': None})
                self.refresh_roi_ui()
                self.save_settings()
            self.temp_roi_start = self.temp_roi_end = None

    def on_close(self):
        self.running = False
        self.root.destroy()

def clear_mac_usb_processes():
    """极其强力地清理 macOS 占用相机的进程（不等待，直接抢占）"""
    processes = ["ptpcamerad", "Photos", "Image Capture", "SonyImagingEdge", "PTPCamera"]
    # 连续快速杀两次
    for _ in range(2):
        for p in processes:
            os.system(f"killall -9 \"{p}\" 2>/dev/null")

def init_camera_with_retry(retries=5):
    """带重试机制的快速抢占初始化"""
    for i in range(retries):
        clear_mac_usb_processes()
        # 杀完瞬间立刻尝试连接，不给系统喘息机会
        try:
            camera = gp.Camera()
            camera.init()
            print(f"相机抢占成功！(尝试次数: {i+1})")
            return camera
        except gp.GPhoto2Error:
            if i == retries - 1:
                raise
            time.sleep(0.2) # 失败了稍等一下再抢
    return None

if __name__ == "__main__":
    cam = None
    try:
        cam = init_camera_with_retry()
        root = tk.Tk()
        app = MotionApp(root, cam)
        root.protocol("WM_DELETE_WINDOW", app.on_close)
        root.mainloop()
    except Exception as e:
        print(f"\n[错误] 无法连接相机: {e}")
        print("请检查：\n1. 相机是否已开启并设为 'PC Remote' 模式\n2. USB 线是否连接稳固\n3. 是否有其他程序（如 Photos）正在运行")
    finally:
        if cam:
            try:
                cam.exit()
            except:
                pass
