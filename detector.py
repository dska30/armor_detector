import cv2
import numpy as np

class Camera:                            #增加摄像头类
    def __init__(self, cam_id=0):
        # 传入摄像头编号，打开摄像头
        self.cap = cv2.VideoCapture(cam_id)

    def is_opened(self):
        # 返回摄像头是否成功打开
        return self.cap.isOpened()

    def read_frame(self):
        # 读取一帧，返回两个值：是否成功、图像
        ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        # 释放摄像头资源
        self.cap.release()

class Armor:                              #增加装甲板类，封装装甲板属性
    def __init__(self, cx, cy, color, box):
        self.cx = cx
        self.cy = cy
        self.color = color
        self.box = box 

class ArmorDetector:       
    def __init__(self, 
            thresh_color_diff=60,                   #这里将形参变得可从外部修改
            kernel=np.ones((3, 3), np.uint8),
            min_area=0.1,
            min_ratio=2.5,
            max_ratio=50000,
            angle_tol=15,
            max_slope=0.45,
            min_dist=18,
            max_dist=10000,
            max_len_ratio=1.6):

        #灯条标准参数
        self.thresh_color_diff = thresh_color_diff     
        self.kernel = kernel
        self.min_area = min_area
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

        self.angle_tol = angle_tol     #灯条成双配对标准参数
        self.max_slope = max_slope
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.max_len_ratio = max_len_ratio

       #图片检测结果存放
    def _detect(self, img):             #考虑到灯条和装甲板应为侦测后得到的结果，所以将每一帧的图片处理用另一个函数保存
        # 每一次检测，结果容器在这里新建
        self.img = img.copy()
        self.all_lights = []
        self.armor_list = []
        self.mask_red = None
        self.mask_blue = None
                #分离红蓝通道
        b, g, r = cv2.split(self.img)
        red_diff = cv2.subtract(r, g)
        blue_diff = cv2.subtract(b, g)
        #二值化
        _, self.mask_red = cv2.threshold(red_diff, self.thresh_color_diff, 255, cv2.THRESH_BINARY)
        _, self.mask_blue = cv2.threshold(blue_diff, self.thresh_color_diff, 255, cv2.THRESH_BINARY)
        #闭开运算保主体
        self.mask_red = cv2.morphologyEx(self.mask_red, cv2.MORPH_CLOSE, self.kernel)
        self.mask_red = cv2.morphologyEx(self.mask_red, cv2.MORPH_OPEN, self.kernel)
        self.mask_blue = cv2.morphologyEx(self.mask_blue, cv2.MORPH_CLOSE, self.kernel)
        self.mask_blue = cv2.morphologyEx(self.mask_blue, cv2.MORPH_OPEN, self.kernel)
        #调用灯条方法，拿到红蓝灯条
        red_lists = self._get_light_list(self.mask_red, "red")
        blue_lists = self._get_light_list(self.mask_blue, "blue")
        self.all_lights = red_lists + blue_lists
        #调用配对方法，拿到装甲板
        self.armor_list = []


    def _get_light_list(self, mask, color):          #灯条识别方法，若符合规则则添加至灯条列表，不对外
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        light_list = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), angle = rect
            box = cv2.boxPoints(rect)
            box = box.astype(int)
            long_side = max(w, h)
            short_side = min(w, h)
            ratio = long_side / short_side
            if ratio > self.max_ratio or ratio < self.min_ratio:
                continue
            if angle < -45:
                angle += 90
            light_list.append({
                "cx": cx, "cy": cy, "w": w, "h": h,
                "angle": angle, "color": color, "box": box
            })
        return light_list

    def _is_pair(self, light1, light2):            #灯条匹配方法，若2灯符合该方法则视为1块装甲板，不对外
        if light1["color"] != light2["color"]:
            return False
        angle_diff = abs(light1["angle"] - light2["angle"])
        if angle_diff > self.angle_tol:
            return False
        dy = abs(light1["cy"] - light2["cy"])
        dx = abs(light1["cx"] - light2["cx"])
        if dx < 1e-6: 
            return False
        if dy / dx > self.max_slope:
            return False
        dist = np.hypot(light1["cx"] - light2["cx"], light1["cy"] - light2["cy"])
        if dist < self.min_dist or dist > self.max_dist:
            return False
        len1 = max(light1["w"], light1["h"])
        len2 = max(light2["w"], light2["h"])
        len_ratio = max(len1, len2) / (min(len1, len2) + 1e-6)
        if len_ratio > self.max_len_ratio:
            return False
        return True

    def _run_detect(self):         #装甲板识别,将成功识别的装甲板返回列表，不对外
        used = [False] * len(self.all_lights)
        for i in range(len(self.all_lights)):
            if not used[i]:
                for j in range(i + 1, len(self.all_lights)):
                    if used[j]:
                        continue
                    l1 = self.all_lights[i]
                    l2 = self.all_lights[j]
                    if self._is_pair(l1, l2):
                        box1 = l1["box"]
                        box2 = l2["box"]
                        all_pts = np.concatenate([box1, box2])
                        armor_rect = cv2.minAreaRect(all_pts)
                        armor_cx, armor_cy = armor_rect[0]
                        armor_box = cv2.boxPoints(armor_rect)
                        armor_box = armor_box.astype(int)
                        armor = Armor(armor_cx, armor_cy, l1["color"], armor_box)    #这里改用类传
                        self.armor_list.append(armor)                     
                        used[i] = True
                        used[j] = True
                        break

    def draw_result(self, our_color="blue"):
        img_copy = self.img.copy()
        # 画灯条
        for light in self.all_lights:
            box = light["box"]
            if light["color"] == "red":
                cv2.drawContours(img_copy, [box], 0, (255, 0, 0), 5)
            else:
                cv2.drawContours(img_copy, [box], 0, (0, 0, 255), 5)
        # 画装甲
        for armor in self.armor_list:
            cx = armor.cx
            cy = armor.cy
            color = armor.color
            box = armor.box
            if color == our_color:
                cv2.drawContours(img_copy, [box], 0, (0, 0, 255), 2)
                cv2.circle(img_copy, (int(cx), int(cy)), 10, (0, 255, 0), -1)
                text = f"({cx:.0f}),({cy:.0f})"
                cv2.putText(img_copy, text, (int(cx)+8, int(cy)-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 1)
            else:
                cv2.drawContours(img_copy, [box], 0, (255, 0, 0), 2)
                cv2.circle(img_copy, (int(cx), int(cy)), 4, (0, 0, 255), -1)
                text = f"({cx:.0f}),({cy:.0f})"
                cv2.putText(img_copy, text, (int(cx)+8, int(cy)-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 1)
        return img_copy
    
    def main(self, frame, our_color="blue"):     #主函数，传参后配对装甲板并画图
        self._detect(frame)
        self._run_detect()
        return self.draw_result(our_color)


if __name__ == "__main__":
    #创建检测器对象
    detector = ArmorDetector()  

    # 实例化摄像头对象，编号0
    cam = Camera(0)

    if not cam.is_opened():
        print("摄像头打开失败，可以换编号试试 1、2")
        exit()

    while True:
        ret, frame = cam.read_frame()
        # 先判断是否读到画面
        if not ret:
            print("读取帧失败")
            break
        
        res_img = detector.main(frame)       
        cv2.imshow("camera window", res_img)

        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 收尾释放
    cam.release()
    cv2.destroyAllWindows()