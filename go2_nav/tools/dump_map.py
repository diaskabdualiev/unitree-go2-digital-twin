import sys, json, rclpy, numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from PIL import Image, ImageDraw
topic, out = sys.argv[1], sys.argv[2]
rclpy.init(); n = rclpy.create_node("dump"); got = []
n.create_subscription(OccupancyGrid, topic, got.append, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
import time; t=time.time()
while not got and time.time()-t<10: rclpy.spin_once(n, timeout_sec=0.2)
m = got[0]; w,h = m.info.width, m.info.height; res=m.info.resolution; ox,oy=m.info.origin.position.x, m.info.origin.position.y
a = np.array(m.data, dtype=np.int16).reshape(h,w)
img = np.full((h,w,3), 128, np.uint8); img[a==0]=255
occ = a>0; img[occ] = np.stack([255-a[occ]*2.2, 255-a[occ]*2.2, 255-a[occ]*1.0],1).clip(0,255)
img[a>=99]=(0,0,0)
im = Image.fromarray(img[::-1]).resize((w*4,h*4), Image.NEAREST); d = ImageDraw.Draw(im)
P = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "assets", "hub", "places.json")))["places"]; H=P["home"]
for k,p in P.items():
    x=(p["x"]-H["x"]-ox)/res*4; y=(h-(p["y"]-H["y"]-oy)/res)*4
    d.ellipse([x-5,y-5,x+5,y+5], outline=(255,0,0), width=2); d.text((x+7,y-6), k, fill=(255,0,0))
im.save(out); print(w,h,res,ox,oy, "cell at pickup:", a[int((P["shop_pickup"]["y"]-H["y"]-oy)/res), int((P["shop_pickup"]["x"]-H["x"]-ox)/res)])
