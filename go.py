import gphoto2 as gp
import os
import time

def clear_mac_usb_processes():
    """杀掉 macOS 上占用相机的默认进程"""
    print("正在清理 macOS 占用相机的底层进程...")
    # 2>/dev/null 是为了防止进程不存在时在控制台输出报错信息
    os.system("killall -9 ptpcamerad 2>/dev/null") 
    time.sleep(1) # 给系统一点时间释放 USB 接口

def trigger_camera():
    clear_mac_usb_processes() # 初始化前先清理
    
    try:
        camera = gp.Camera()
        print("正在初始化相机连接...")
        camera.init()
        print("相机连接成功！准备触发...")
        
        # 触发快门
        camera.trigger_capture() 
        print("拍照完成！")
        
        camera.exit()
    except gp.GPhoto2Error as e:
        print(f"相机通信错误: {e}")
        if e.code == -53:
            print("👉 提示：仍然报 -53 错误，请检查是否有其他软件（如 Sony Imaging Edge, Lightroom）正在后台运行。")

if __name__ == "__main__":
    trigger_camera()
