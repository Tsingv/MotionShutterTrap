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
UI_TICK_MS = 16
BG_INITIAL_VARIANCE = 25.0
BG_MAX_VARIANCE = 3600.0
BG_STD_WEIGHT = 2.5
BG_VARIANCE_LEARN_MULTIPLIER = 2.0
MOTION_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

def clear_mac_usb_processes():
    """极其强力地清理 macOS 占用相机的进程（不等待，直接抢占）"""
    processes = ["ptpcamerad", "Photos", "Image Capture", "SonyImagingEdge", "PTPCamera"]
    for _ in range(2):
        for p in processes:
            os.system(f"killall -9 \"{p}\" 2>/dev/null")

class MotionApp:
    def __init__(self, root, camera):
        self.root = root
        self.camera = camera
        self.root.title("Sony Professional Motion Control - macOS Optimized")
        self.root.geometry("1100x750")
        
        # 线程安全锁与队列
        self.data_lock = threading.Lock()
        self.preview_lock = threading.Lock()
        self.frame_queue = queue.Queue(maxsize=1)
        self.render_queue = queue.Queue(maxsize=1)
        self.preview_canvas_size = (1, 1)
        
        # 捕获状态控制
        self.last_capture_time = 0
        self.capture_cooldown = 0.25 # 目标 4fps
        self.learn_speed = 0.01
        
        # 核心数据状态
        self.serial_number = self.get_camera_serial()
        self.roi_configs = []
        self.rotation_state = 0 
        self.load_settings() 
        
        # 几何状态
        self.img_w, self.img_h = 1, 1
        self.disp_w, self.disp_h = 1, 1
        self.off_x, self.off_y = 0, 0
        
        # 交互状态
        self.running = True
        self.is_adding_roi = False
        self.temp_roi_start = None 
        self.temp_roi_end = None   
        self.temp_roi_id = None
        
        # Canvas 缓存
        self.img_id = None
        self.roi_rect_ids = {} 
        self.roi_text_ids = {} 
        
        self.setup_ui()
        self.camera_thread = threading.Thread(target=self.camera_worker, daemon=True)
        self.preview_thread = threading.Thread(target=self.preview_worker, daemon=True)
        self.camera_thread.start()
        self.preview_thread.start()
        self.update_ui_loop()

    def get_camera_serial(self):
        try:
            config = self.camera.get_config()
            for name in ['serialnumber', 'deviceinfo']:
                try:
                    return config.get_child_by_name(name).get_value()
                except: pass
            return "unknown_camera"
        except: return "generic_camera"

    def load_settings(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f:
                    data = json.load(f)
                    cam_data = data.get(self.serial_number, {})
                    self.rotation_state = cam_data.get('rotation', 0)
                    for roi in cam_data.get('rois', []):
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
            runtime_keys = ['bg', 'bg_mean', 'bg_var', 'resample_requested']
            for roi in self.roi_configs:
                save_rois.append({k: v for k, v in roi.items() if k not in runtime_keys})
            data[self.serial_number] = {'rotation': self.rotation_state, 'rois': save_rois}
            with open(CONFIG_FILE, 'w') as f:
                json.dump(data, f, indent=4)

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
        ttk.Label(self.ctrl_panel, text="背景更新速度:").pack(padx=10, anchor="w")
        ttk.Scale(self.ctrl_panel, from_=0, to=100, variable=self.learn_speed_var, command=self.set_learn_speed).pack(fill="x", padx=10)

        self.list_container = ttk.Frame(self.ctrl_panel)
        self.list_container.pack(fill="both", expand=True)
        self.list_canvas = tk.Canvas(self.list_container, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self.list_container, orient="vertical", command=self.list_canvas.yview)
        self.roi_list_frame = ttk.Frame(self.list_canvas)
        self.roi_list_frame.bind("<Configure>", lambda e: self.list_canvas.configure(scrollregion=self.list_canvas.bbox("all")))
        self.list_canvas.create_window((0, 0), window=self.roi_list_frame, anchor="nw")
        self.list_canvas.configure(yscrollcommand=self.scrollbar.set)
        self.list_canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.list_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.refresh_roi_ui()

    def _on_mousewheel(self, event):
        self.list_canvas.yview_scroll(int(-1*(event.delta)), "units")

    def set_learn_speed(self, val):
        self.learn_speed = float(val) / 1000.0

    def put_latest(self, target_queue, item):
        try:
            while True:
                target_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            target_queue.put_nowait(item)
        except queue.Full:
            pass

    def refresh_roi_ui(self):
        for widget in self.roi_list_frame.winfo_children(): widget.destroy()
        self.canvas.delete("roi")
        self.roi_rect_ids.clear()
        self.roi_text_ids.clear()
        with self.data_lock:
            for i, config in enumerate(self.roi_configs):
                f = ttk.LabelFrame(self.roi_list_frame, text=f"ROI #{i}", padding=8)
                f.pack(fill="x", padx=5, pady=5)
                tk.Label(f, text=f"阈值: {int(config['threshold'])}").pack(anchor="w")
                ttk.Scale(f, from_=0, to=255, value=config['threshold'], command=lambda v, idx=i: self.set_param(idx, 'threshold', v)).pack(fill="x")
                tk.Label(f, text=f"灵敏度: {int(config['sensitivity']*100)}%").pack(anchor="w")
                ttk.Scale(f, from_=0, to=100, value=config['sensitivity']*100, command=lambda v, idx=i: self.set_param(idx, 'sensitivity', v)).pack(fill="x")
                btn_row = ttk.Frame(f); btn_row.pack(fill="x", pady=2)
                ttk.Button(btn_row, text="重采样", width=8, command=lambda idx=i: self.request_resample(idx)).pack(side="left")
                ttk.Button(btn_row, text="删除", width=6, command=lambda idx=i: self.remove_roi(idx)).pack(side="right")

    def set_param(self, idx, key, val):
        with self.data_lock:
            if idx < len(self.roi_configs):
                v = float(val)
                self.roi_configs[idx][key] = v/100.0 if key == 'sensitivity' else int(v)

    def request_resample(self, idx):
        with self.data_lock:
            if idx < len(self.roi_configs): self.roi_configs[idx]['resample_requested'] = True

    def remove_roi(self, idx):
        with self.data_lock:
            if idx < len(self.roi_configs): self.roi_configs.pop(idx)
        self.refresh_roi_ui(); self.save_settings()

    def camera_worker(self):
        while self.running:
            frame_raw = self.get_frame_raw()
            self.quick_drain_events() # 持续清理

            if frame_raw is None:
                time.sleep(0.01); continue
            
            h, w = frame_raw.shape[:2]
            motion_any = False
            lr = self.learn_speed
            roi_feedback = []

            with self.data_lock:
                roi_snapshot = [
                    (
                        i,
                        roi,
                        tuple(roi['rect_norm']),
                        int(roi['threshold']),
                        float(roi['sensitivity']),
                        roi.get('bg_mean', roi.get('bg')),
                        roi.get('bg_var'),
                        bool(roi.get('resample_requested')),
                    )
                    for i, roi in enumerate(self.roi_configs)
                ]

            for i, roi, rect_norm, threshold, sensitivity, bg_mean, bg_var, resample_requested in roi_snapshot:
                nx, ny, nw, nh = rect_norm
                px, py, pw, ph = int(nx*w), int(ny*h), int(nw*w), int(nh*h)
                if pw <= 5 or ph <= 5: continue
                roi_gray = cv2.GaussianBlur(cv2.cvtColor(frame_raw[py:py+ph, px:px+pw], cv2.COLOR_BGR2GRAY), (21,21), 0)
                roi_float = roi_gray.astype(np.float32)
                if (
                    resample_requested
                    or bg_mean is None
                    or bg_var is None
                    or bg_mean.shape != roi_gray.shape
                    or bg_var.shape != roi_gray.shape
                ):
                    bg_mean = roi_float.copy()
                    bg_var = np.full(roi_gray.shape, BG_INITIAL_VARIANCE, dtype=np.float32)
                    with self.data_lock:
                        if any(current is roi for current in self.roi_configs):
                            roi['bg_mean'] = bg_mean
                            roi['bg_var'] = bg_var
                            roi.pop('bg', None)
                            roi['resample_requested'] = False

                delta = cv2.absdiff(roi_float, bg_mean)
                adaptive_threshold = np.minimum(
                    threshold + BG_STD_WEIGHT * np.sqrt(bg_var),
                    255.0,
                )
                thresh = (delta > adaptive_threshold).astype(np.uint8) * 255
                thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, MOTION_OPEN_KERNEL)
                change = cv2.countNonZero(thresh) / (pw * ph)
                is_m = change > sensitivity
                if lr > 0:
                    variance_lr = min(lr * BG_VARIANCE_LEARN_MULTIPLIER, 0.05)
                    cv2.accumulateWeighted((roi_float - bg_mean) ** 2, bg_var, variance_lr)
                    np.minimum(bg_var, BG_MAX_VARIANCE, out=bg_var)
                    if not is_m:
                        cv2.accumulateWeighted(roi_float, bg_mean, lr)
                if is_m: motion_any = True
                roi_feedback.append({'norm': (nx, ny, nw, nh), 'change': change, 'triggered': is_m, 'id': i})
            
            self.put_latest(self.frame_queue, {'frame': frame_raw, 'feedback': roi_feedback})

            now = time.time()
            if motion_any and (now - self.last_capture_time) > self.capture_cooldown:
                try:
                    self.camera.trigger_capture()
                    self.last_capture_time = now
                except: self.quick_drain_events(500)

    def preview_worker(self):
        while self.running:
            try:
                data = self.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            frame = data['frame']
            feedback = data['feedback']
            ih, iw = frame.shape[:2]
            with self.preview_lock:
                cw, ch = self.preview_canvas_size

            if iw <= 0 or ih <= 0 or cw <= 1 or ch <= 1:
                continue

            ratio = min(cw/iw, ch/ih)
            disp_w, disp_h = max(1, int(iw*ratio)), max(1, int(ih*ratio))
            off_x, off_y = (cw-disp_w)//2, (ch-disp_h)//2

            resized = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
            img_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            preview = Image.fromarray(img_rgb)
            self.put_latest(self.render_queue, {
                'preview': preview,
                'feedback': feedback,
                'geometry': (disp_w, disp_h, off_x, off_y),
            })

    def quick_drain_events(self, timeout_ms=1):
        try:
            start = time.time()
            while (time.time() - start) < (timeout_ms/1000.0):
                event_type, _ = self.camera.wait_for_event(1)
                if event_type == gp.GP_EVENT_TIMEOUT: break
        except: pass

    def get_frame_raw(self):
        try:
            cf = self.camera.capture_preview()
            img = cv2.imdecode(np.frombuffer(cf.get_data_and_size(), dtype=np.uint8), cv2.IMREAD_COLOR)
            with self.data_lock:
                rotation_state = self.rotation_state
            if rotation_state == 1: return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif rotation_state == 2: return cv2.rotate(img, cv2.ROTATE_180)
            elif rotation_state == 3: return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            return img
        except: return None

    def update_ui_loop(self):
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        with self.preview_lock:
            self.preview_canvas_size = (cw, ch)

        try:
            data = self.render_queue.get_nowait()
            feedback = data['feedback']
            self.disp_w, self.disp_h, self.off_x, self.off_y = data['geometry']
            
            self.photo = ImageTk.PhotoImage(image=data['preview'])
            if self.img_id is None: self.img_id = self.canvas.create_image(self.off_x, self.off_y, image=self.photo, anchor="nw", tags="img")
            else: self.canvas.itemconfig(self.img_id, image=self.photo); self.canvas.coords(self.img_id, self.off_x, self.off_y)

            seen_ids = set()
            for item in feedback:
                rid = item['id']; nx, ny, nw, nh = item['norm']
                seen_ids.add(rid)
                x1, y1 = self.off_x + nx*self.disp_w, self.off_y + ny*self.disp_h
                x2, y2 = x1 + nw*self.disp_w, y1 + nh*self.disp_h
                color = "red" if item['triggered'] else "#00FF00"
                if rid not in self.roi_rect_ids:
                    self.roi_rect_ids[rid] = self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2, tags="roi")
                    self.roi_text_ids[rid] = self.canvas.create_text(x1, y1-5, text="", fill=color, anchor="sw", tags="roi")
                self.canvas.coords(self.roi_rect_ids[rid], x1, y1, x2, y2)
                self.canvas.itemconfig(self.roi_rect_ids[rid], outline=color)
                self.canvas.coords(self.roi_text_ids[rid], x1, y1-5)
                self.canvas.itemconfig(self.roi_text_ids[rid], text=f"#{rid} {item['change']:.1%}", fill=color)
            for rid in list(self.roi_rect_ids):
                if rid not in seen_ids:
                    self.canvas.delete(self.roi_rect_ids.pop(rid))
                    self.canvas.delete(self.roi_text_ids.pop(rid))
        except queue.Empty: pass
        self.root.after(UI_TICK_MS, self.update_ui_loop)

    def on_mouse_down(self, event):
        if self.is_adding_roi: self.temp_roi_start = (event.x, event.y)

    def on_mouse_move(self, event):
        if self.is_adding_roi and self.temp_roi_start: 
            if self.temp_roi_id is None:
                self.temp_roi_id = self.canvas.create_rectangle(self.temp_roi_start[0], self.temp_roi_start[1], event.x, event.y, outline="white", dash=(4,4), tags="temp_roi")
            else:
                self.canvas.coords(self.temp_roi_id, self.temp_roi_start[0], self.temp_roi_start[1], event.x, event.y)

    def on_mouse_up(self, event):
        if self.is_adding_roi and self.temp_roi_start:
            nx1, ny1 = (self.temp_roi_start[0]-self.off_x)/self.disp_w, (self.temp_roi_start[1]-self.off_y)/self.disp_h
            nx2, ny2 = (event.x-self.off_x)/self.disp_w, (event.y-self.off_y)/self.disp_h
            nx, ny = max(0, min(1, min(nx1, nx2))), max(0, min(1, min(ny1, ny2)))
            nw, nh = max(0, min(1, abs(nx1-nx2))), max(0, min(1, abs(ny1-ny2)))
            if nw > 0.01 and nh > 0.01:
                with self.data_lock: self.roi_configs.append({'rect_norm': [nx, ny, nw, nh], 'threshold': 25, 'sensitivity': 0.05, 'bg_mean': None, 'bg_var': None})
                self.refresh_roi_ui(); self.save_settings()
            self.canvas.delete("temp_roi")
            self.temp_roi_start = None
            self.temp_roi_id = None

    def toggle_add_mode(self):
        self.is_adding_roi = not self.is_adding_roi
        self.add_btn.config(text="停止添加" if self.is_adding_roi else "添加监控区域")

    def rotate(self, dir):
        if self.roi_configs and not messagebox.askyesno("确认", "旋转将清空配置"): return
        with self.data_lock: self.rotation_state = (self.rotation_state + dir) % 4; self.roi_configs = []
        self.refresh_roi_ui(); self.save_settings()

    def on_close(self): self.running = False; self.root.destroy()

def init_camera_with_retry(retries=5):
    for i in range(retries):
        clear_mac_usb_processes()
        try:
            camera = gp.Camera(); camera.init(); return camera
        except:
            if i == retries - 1: raise
            time.sleep(0.2)

if __name__ == "__main__":
    try:
        cam = init_camera_with_retry()
        root = tk.Tk(); app = MotionApp(root, cam)
        root.protocol("WM_DELETE_WINDOW", app.on_close); root.mainloop()
        cam.exit()
    except Exception as e: print(f"Error: {e}")
