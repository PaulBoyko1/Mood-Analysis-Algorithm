import sys, time, os
import cv2
import numpy as np
import torch, torch.nn as nn
from torchvision import models, transforms
import matplotlib.pyplot as plt

# usage
#   python3 mood_demo.py            -> webcam
#   python3 mood_demo.py video.mp4  -> video file
# press q to stop, then the summary plot is saved as mood_summary.png

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
T = 16            # gru looks at the last 16 frames, same as training
STEP = 0.22       # seconds between frames we keep, ravdess clips are ~3.5s for 16 frames
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# resnet18 from test 6 (saved in half precision so we turn it back to float)
resnet = models.resnet18()
resnet.fc = nn.Linear(512, 7)
resnet.load_state_dict({k: v.float() for k, v in torch.load("resnet18_fer.pt", map_location="cpu").items()})
resnet = resnet.to(device).eval()
backbone = nn.Sequential(*list(resnet.children())[:-1])  # resnet without fc

# same gru as rnn_video.ipynb
class FrameGRU(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.drop = nn.Dropout(0.3)
        self.gru = nn.GRU(512, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 7)
    def forward(self, x):  # (batch, 16, 512)
        _, h = self.gru(self.drop(x))
        return self.out(h[-1])

gru = None
if os.path.exists("frame_gru.pt"):
    gru = FrameGRU()
    gru.load_state_dict(torch.load("frame_gru.pt", map_location="cpu"))
    gru = gru.to(device).eval()
else:
    print("no frame_gru.pt, using resnet only (single frame)")

# same preprocessing as training
prep = transforms.Compose([transforms.ToPILImage(), transforms.Grayscale(3), transforms.Resize((96, 96)),
                           transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])

# yunet face detector from pauls script
detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320),
                                     score_threshold=0.8, nms_threshold=0.3, top_k=5000)

# simple tracker, match each face to the closest face from before
tracks = {}       # id -> dict(center, last_seen, feats, last_add, label)
next_id = 1
history = {}      # id -> list of (time, label)

def match(cx, cy, w, now):
    global next_id
    best, best_d = None, None
    for tid, tr in tracks.items():
        d = np.hypot(cx - tr["center"][0], cy - tr["center"][1])
        if d < w and (best_d is None or d < best_d):  # closer than one face width
            best, best_d = tid, d
    if best is None:
        best = next_id; next_id += 1
        tracks[best] = {"feats": [], "last_add": 0, "label": None}
        history[best] = []
    tracks[best]["center"] = (cx, cy); tracks[best]["last_seen"] = now
    return best

src = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(src)
if not cap.isOpened():
    print("could not open", src); sys.exit()
start = time.time()
fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_i = 0

while True:
    ok, frame = cap.read()
    if not ok: break
    frame_i += 1
    # for a video file use video time, for webcam use real time
    now = frame_i / fps if src != 0 else time.time() - start
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if faces is not None:
        for face in faces:
            x, y, bw, bh = face[:4].astype(int)
            x, y = max(x, 0), max(y, 0)
            crop = gray[y:y+bh, x:x+bw]
            if crop.size == 0: continue
            tid = match(x + bw / 2, y + bh / 2, bw, now)
            tr = tracks[tid]

            if now - tr["last_add"] >= STEP:
                with torch.no_grad():
                    fe = backbone(prep(crop).unsqueeze(0).to(device)).flatten(1)  # (1, 512)
                    tr["feats"] = (tr["feats"] + [fe.cpu()])[-T:]
                    tr["last_add"] = now
                    if gru is not None and len(tr["feats"]) == T:
                        pred = gru(torch.cat(tr["feats"]).unsqueeze(0).to(device)).argmax(1).item()
                    else:
                        # not enough frames yet (or no gru), use resnet on this frame
                        pred = resnet.fc(fe).argmax(1).item()
                tr["label"] = CLASSES[pred]
                history[tid].append((now, pred))

            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            if tr["label"]:
                cv2.putText(frame, f"P{tid}: {tr['label']}", (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # forget people that left the screen for more than 2 seconds
    for tid in [t for t, tr in tracks.items() if now - tr["last_seen"] > 2]:
        del tracks[tid]

    cv2.imshow("Mood Analysis", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release()
cv2.destroyAllWindows()

# summary after the video
history = {tid: h for tid, h in history.items() if len(h) >= 5}  # drop short false detections
if not history:
    print("no faces found"); sys.exit()

fig, ax = plt.subplots(1, 2, figsize=(14, 4 + len(history) * 0.3))
colors = plt.cm.tab10(np.arange(7))
for row, (tid, h) in enumerate(history.items()):
    ts = [t for t, _ in h]; ps = [p for _, p in h]
    ax[0].scatter(ts, [row] * len(ts), c=colors[ps], s=60, marker="|")
    counts = np.bincount(ps, minlength=7) / len(ps) * 100
    print(f"P{tid}: " + ", ".join(f"{CLASSES[i]} {counts[i]:.0f}%" for i in np.argsort(-counts) if counts[i] > 0))
ax[0].set_yticks(range(len(history))); ax[0].set_yticklabels([f"P{t}" for t in history])
ax[0].set_xlabel("seconds"); ax[0].set_title("mood over time per person")
for i, c in enumerate(CLASSES): ax[0].scatter([], [], color=colors[i], label=c)
ax[0].legend(bbox_to_anchor=(1, 1), loc="upper left", fontsize=8)

all_p = [p for h in history.values() for _, p in h]
overall = np.bincount(all_p, minlength=7) / len(all_p) * 100
ax[1].bar(CLASSES, overall, color=colors)
ax[1].set_ylabel("% of time"); ax[1].set_title("overall mood (everyone)")
plt.tight_layout(); plt.savefig("mood_summary.png", dpi=120)
print("saved mood_summary.png")
plt.show()
