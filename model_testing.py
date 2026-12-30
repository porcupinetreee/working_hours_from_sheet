# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 19:07:02 2026

@author: turan
"""

import cv2
import torch
from torch import nn
import matplotlib.pyplot as plt
import numpy as np

from IPython import get_ipython
get_ipython().run_line_magic("matplotlib", "qt")


device = "cuda" if torch.cuda.is_available() else "cpu"

def prepare(box, m=3):
    x, y, w, h = box
    cell = binary[y+m:y+h-m, x+m:x+w-m]                      # cut out the box

    x, y, w, h = cv2.boundingRect(cv2.findNonZero(cell))     # crop to the ink
    ink = cell[y:y+h, x:x+w]

    scale = min(20 / h, 90 / w)                              # about 20 high, like QMNIST
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    ink = cv2.resize(ink, (new_w, new_h), interpolation=cv2.INTER_AREA)

    out = np.zeros((28, 96), dtype=np.uint8)
    top, left = (28 - new_h) // 2, (96 - new_w) // 2         # center it
    out[top:top+new_h, left:left+new_w] = ink
    return out

class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.lstm = nn.LSTM(64 * 7, 128, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, 11)

    def forward(self, x):
        x = self.cnn(x)
        x = x.permute(0, 3, 1, 2)
        x = x.flatten(2)
        x, _ = self.lstm(x)
        return self.fc(x)

def decode(logits):
    texts = []
    for row in logits.argmax(2).tolist():
        text = ""
        prev = 10
        for k in row:
            if k != prev and k != 10:
                text += str(k)
            prev = k
        texts.append(text)
    return texts
    
def crop_resize_image(inversed_image):
        x, y, w, h = cv2.boundingRect(cv2.findNonZero(inversed_image))
        digit = inversed_image[y:y+h, x:x+w]
        
        scale = 20 / max(w, h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
       
        resized_image = np.zeros((28, 28), dtype=np.uint8)
        top, left = (28 - new_h) // 2, (28 - new_w) // 2
        resized_image[top:top+new_h, left:left+new_w] = digit
        return resized_image
 
def in_out_image(num):
    _, inversed_img = cv2.threshold(num, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return inversed_img

def ink_ratio(box, m=4):
    x, y, w, h = box
    cell = binary[(y+m):(y-m+h),(x+m):(x-m+w)]   # cut m pixels inside every edge
    return cv2.countNonZero(cell)/cell.size                 # white pixels / all pixels
       
model = CRNN().to(device)
model.load_state_dict(torch.load("crnn_v2.pth", weights_only=True))
model.eval()


ref = cv2.imread("H:\my_projects\Timesheets\data2.jpeg", cv2.IMREAD_GRAYSCALE)
H, W = ref.shape
ref = cv2.resize(ref, (2000, round(2000 * H / W)))




plt.imshow(ref, cmap="gray")
plt.title("1: sol üst, 2: sağ üst, 3: sağ alt, 4: sol alt")
plt.subplots_adjust(left=0, right=1, bottom=0, top=0.95)   # new: remove the white margins
plt.get_current_fig_manager().window.showMaximized()  
ref_pts = np.float32(plt.ginput(4, timeout=0))   # click 1, 2, 3, 4
des_pts = np.float32([[0,0],[2000,0],[2000,860],[0,860]])
M = cv2.getPerspectiveTransform(ref_pts, des_pts)
plt.close()

table = cv2.warpPerspective(ref, M, (2000, 860))


binary = cv2.adaptiveThreshold(table, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 100))   # 1 en, 100 boy
vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 1))   # 1 en, 100 boy
horz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel2)

table_color = cv2.cvtColor(table, cv2.COLOR_GRAY2RGB)
table_color[vert > 0] = (255, 0, 0)
table_color[horz > 0] = (255, 0, 0)



grid = cv2.bitwise_or(vert, horz)
grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))
h_t, w_t = grid.shape
cv2.rectangle(grid, (0, 0), (w_t - 1, h_t - 1), 255, 5)

contours, _ = cv2.findContours(255 - grid, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
boxes = [cv2.boundingRect(c) for c in contours]
boxes = [b for b in boxes if b[2] > 60 and b[3] > 30]
print("kutu sayısı:", len(boxes))

N_COLS = 16
boxes.sort(key=lambda b: b[1])                              # yukarıdan aşağı
rows = [sorted(boxes[i:i + N_COLS], key=lambda b: b[0])     # soldan sağa
        for i in range(0, len(boxes), N_COLS)]

print(len(rows), [len(r) for r in rows])

check = cv2.cvtColor(table, cv2.COLOR_GRAY2RGB)
for r, row in enumerate(rows):
    for c, (x, y, w, h) in enumerate(row):
        cv2.putText(check, f"{r},{c}", (x + 5, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)

plt.figure()
plt.imshow(check)
plt.show()

box_pics = []   
for i in range(13):
    for j in range(16):
        if ink_ratio(rows[i][j])>0.1:
            box_pics.append((i, j, rows[i][j]))
            
results = []
for r, c, box in box_pics:
    if r < 2:
        continue
    pic = prepare(box)
    x = torch.tensor(pic, dtype=torch.float32)[None, None] / 255
    with torch.no_grad():
        text = decode(model(x.to(device)))[0]
    results.append((r, c, text, pic))

fig, axes = plt.subplots(5, 8, figsize=(16, 8))
for ax in axes.flat:
    ax.axis("off")
for ax, (r, c, text, pic) in zip(axes.flat, results):
    ax.imshow(pic, cmap="gray")
    ax.set_title(f"{r},{c} → {text}")
plt.show()