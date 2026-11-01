
import numpy as np

f = np.load("data/classification/wrist/labels/ep19_brick3.npz")


# List the array names stored inside
print(f.files)            # e.g. ['x', 'y', 'labels']

# Access an array by name
mask=f['mask']                                            
name=f['name']
mesh=f['mesh']
damaged=f['damaged']
defect_pixels=f['defect_pixels']
defect_visible=defect_pixels >= 20


print('mask: ', mask[0])
print('mask sum: ',mask.sum())
print('name: ', name)
print('mesh: ', mesh)
print('damaged: ', damaged)
print('defect_pixels: ', defect_pixels)
print('defect_visible: ', defect_visible)


import matplotlib.pyplot as plt
from PIL import Image

rgb = np.array(Image.open("data/classification/wrist/images/ep19_brick3.png"))
plt.imshow(rgb)
plt.imshow(f['mask'], alpha=0.4, cmap='Greens')   # target brick in green
plt.title(f"{f['mesh']}  damaged={bool(f['damaged'])}  defect_visible={bool(f['defect_visible'])}")
plt.show()