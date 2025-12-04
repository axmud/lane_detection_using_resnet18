import carla
import random
import time
import numpy as np
import cv2
import torch
from torchvision import transforms
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


weather_options = [
        carla.WeatherParameters.ClearNoon,
        carla.WeatherParameters.CloudyNoon,
        carla.WeatherParameters.WetNoon,
        carla.WeatherParameters.WetCloudyNoon,
        carla.WeatherParameters.MidRainyNoon,
        carla.WeatherParameters.HardRainNoon,
        carla.WeatherParameters.SoftRainNoon,
        carla.WeatherParameters.ClearSunset,
        carla.WeatherParameters.CloudySunset,
        carla.WeatherParameters.WetSunset,
        carla.WeatherParameters.WetCloudySunset,
        carla.WeatherParameters.MidRainSunset,
        carla.WeatherParameters.HardRainSunset,
        carla.WeatherParameters.SoftRainSunset,
        carla.WeatherParameters(
cloudiness=100,
precipitation=0,
precipitation_deposits=0,
wind_intensity=0,
sun_azimuth_angle=0,
sun_altitude_angle=0,
fog_density=0,
fog_distance=0,
wetness=0,
fog_falloff=0,
scattering_intensity=0,
mie_scattering_scale=0,
rayleigh_scattering_scale=0,
dust_storm=0)
    ]
tm_port = 8000
sprawn_vehicles = []
sprawn_vehicles_num = 50
IMG_HEIGHT = 600
IMG_WIDTH =800
relative_transform = carla.Transform(carla.Location(x=1.5, z=1.7),carla.Rotation(pitch=0))
latest_image = {"data": None}
weather_index = 0
maps_list = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD_Opt"]
map_index = 0
model_path = "lane_segnet.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)
MODEL_IMG_HEIGHT = 256
MODEL_IMG_WIDTH = 512
ROI_RATIO = 0.45   # bottom 45% of the image
LANE_THRESH = 0.5  # probability threshold
transform_img = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((MODEL_IMG_HEIGHT, MODEL_IMG_WIDTH)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_lanesegnet(model_path, device=DEVICE):
    """
    Load LaneSegNet weights and return a ready model.
    """
    model = LaneSegNet().to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

def apply_lanesegnet_on_frame(bgr_frame,
                              model,
                              device=DEVICE,
                              roi_ratio=ROI_RATIO,
                              thresh=LANE_THRESH,
                              lane_color=(255, 0, 0)):
    """
    bgr_frame : HxWx3 BGR numpy array
    model     : LaneSegNet (already loaded & eval)
    returns   : result_frame (BGR) with lane overlay
    """
    if bgr_frame is None or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError("bgr_frame must be HxWx3 BGR image")

    h, w, _ = bgr_frame.shape

    # --- 1. Define ROI: bottom roi_ratio of the image ---
    roi_height = int(h * roi_ratio)
    y_start = h - roi_height          # start row (e.g. 0.55h)
    y_end = h                          # bottom

    roi_bgr = bgr_frame[y_start:y_end, :, :]

    # --- 2. BGR → RGB for model ---
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

    # --- 3. To tensor & resize ---
    with torch.no_grad():
        inp = transform_img(roi_rgb).unsqueeze(0).to(device)  # [1, 3, H, W]

        # --- 4. Forward pass ---
        logits = model(inp)         # [1, 1, 256, 512] typically
        probs = torch.sigmoid(logits)[0, 0]   # [H, W]

    # --- 5. Threshold to binary mask ---
    mask = (probs.cpu().numpy() > thresh).astype(np.uint8)   # 0/1

    # --- 6. Resize mask back to ROI spatial size ---
    mask_resized = cv2.resize(
        mask,
        (roi_bgr.shape[1], roi_bgr.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )  # shape: roi_height x w

    # --- 7. Create overlay on copy of original frame ---
    result = bgr_frame.copy()
    roi_result = result[y_start:y_end, :, :]

    # Build 3-channel boolean mask index
    mask_bool = mask_resized.astype(bool)
    roi_result[mask_bool] = lane_color  # paint lane pixels

    result[y_start:y_end, :, :] = roi_result

    return result


class UpBlock(nn.Module):
    """
    Decoder block for upsampling + skip connection.
    """
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class LaneSegNet(nn.Module):
    """
    ResNet-18 Encoder + UNet Decoder for Lane Segmentation.
    Output: num_classes x H x W logits (apply sigmoid outside).
    """
    def __init__(self, num_classes=1, pretrained=False):
        super().__init__()

        # Load encoder (ResNet-18 backbone)
        if pretrained:
            # For newer torchvision versions you may need:
            # from torchvision.models import ResNet18_Weights
            # backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            backbone = resnet18(weights=None)  # change manually if needed
        else:
            backbone = resnet18(weights=None)

        # Use convolutional layers from ResNet-18
        self.conv1   = backbone.conv1   # 64 filters
        self.bn1     = backbone.bn1
        self.relu    = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1  = backbone.layer1  # out: 64
        self.layer2  = backbone.layer2  # out: 128
        self.layer3  = backbone.layer3  # out: 256
        self.layer4  = backbone.layer4  # out: 512

        # Decoder blocks
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64,  64)
        self.up1 = UpBlock(64,  64,  64)

        # Final output conv
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]

        # ----- Encoder -----
        x0 = self.relu(self.bn1(self.conv1(x)))     # H/2
        x1 = self.layer1(self.maxpool(x0))          # H/4
        x2 = self.layer2(x1)                        # H/8
        x3 = self.layer3(x2)                        # H/16
        x4 = self.layer4(x3)                        # H/32

        # ----- Decoder -----
        d4 = self.up4(x4, x3)                       # H/16
        d3 = self.up3(d4, x2)                       # H/8
        d2 = self.up2(d3, x1)                       # H/4
        d1 = self.up1(d2, x0)                       # H/2

        # Upsample to original input size
        d0 = F.interpolate(d1, size=(H, W), mode="bilinear", align_corners=False)

        logits = self.final_conv(d0)
        return logits


def load_new_world(client, town_name):
    new_world = client.load_world(town_name)
    settings = new_world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    new_world.apply_settings(settings)
    return new_world


def destroy_vehicles():
    global sprawn_vehicles
    try:
        for vehicle in list(sprawn_vehicles):  # iterate over a copy
            try:
                vehicle.destroy()
            except Exception as e:
                print("Error destroying vehicle:", e)
        sprawn_vehicles.clear()
    except Exception as e:
        print("error in destroy_vehicles: ", e)
    print("Vehicles are destroyed")


def destroy_camera(camera):
    try:
        # stop stream & detach callback
        camera.stop()
        camera.listen(lambda image: None)  # clear callback
        time.sleep(0.1)  # small delay to let C++ side flush
    except Exception as e:
        print("Error stopping camera:", e)
    try:
        camera.destroy()
    except Exception as e:
        print("Error destroying camera:", e)
    print("Camera is destroyed")


def change_map(camera_rgb):
    """
    Destroy current actors, load next map, re-create everything.
    Returns: new_world, new_camera_rgb, new_ego_vehicle
    """
    global maps_list, map_index

    destroy_camera(camera_rgb)
    destroy_vehicles()

    new_client = connect_carla_and_create_client()

    print(f"Loading new world: {maps_list[map_index]}")
    new_world = load_new_world(new_client, maps_list[map_index])

    set_weather(new_world)

    new_tm = create_traffic_manager(new_client)

    create_sprawn_vehicles(new_world)

    new_ego_vehicle = create_ego_vehicle(new_world)

    new_camera_rgb = create_rgb_camera(new_world, new_ego_vehicle)

    listen_rgb_camera(new_camera_rgb)

    print(f"Map: {maps_list[map_index]}")

    map_index = map_index + 1
    if map_index == len(maps_list):
        map_index = 0

    return new_world, new_camera_rgb, new_ego_vehicle


def change_weather(world):
    global weather_index, weather_options
    world.set_weather(weather_options[weather_index])
    print("Weather changed to {}".format(weather_index))
    weather_index += 1
    if weather_index >= len(weather_options):
        weather_index = 0


def show_camera_image(image):
    global latest_image
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))
    bgr = array[:, :, :3].copy()
    latest_image["data"] = bgr


def listen_rgb_camera(camera_rgb):
    camera_rgb.listen(lambda image: show_camera_image(image))


def warmup_world(world):
    for _ in range(5):
        world.tick()
        time.sleep(0.01)


def create_rgb_camera(world, vehicle):
    global IMG_HEIGHT, IMG_WIDTH
    blueprint_library = world.get_blueprint_library()
    cmr_rgb = blueprint_library.find('sensor.camera.rgb')
    cmr_rgb.set_attribute('role_name', 'camera')
    cmr_rgb.set_attribute('image_size_x', str(IMG_WIDTH))
    cmr_rgb.set_attribute('image_size_y', str(IMG_HEIGHT))
    cmr_rgb.set_attribute('fov', '90')
    camera_rgb = world.spawn_actor(cmr_rgb, relative_transform, attach_to=vehicle)
    return camera_rgb


def create_ego_vehicle(world, autopilot=True):
    global sprawn_vehicles, tm_port
    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.filter("vehicle.tesla.model3")[0]
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    while True:
        try:
            vehicle = world.spawn_actor(vehicle_bp, random.choice(spawn_points))
            if vehicle:
                sprawn_vehicles.append(vehicle)
                print("Ego vehicle created")
                break
        except Exception as e:
            print(f"There is an error while creating ego vehicle :{e}\nTrying again...", flush=True)
    if autopilot:
        vehicle.set_autopilot(True, tm_port)
    return vehicle


def create_sprawn_vehicles(world):
    global sprawn_vehicles, tm_port
    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.filter('*vehicle*')
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    for _ in range(sprawn_vehicles_num):
        try:
            vehicle = world.spawn_actor(random.choice(vehicle_bp), random.choice(spawn_points))
            if vehicle:
                sprawn_vehicles.append(vehicle)
        except RuntimeError:
            continue
    for vehicle in sprawn_vehicles:
        vehicle.set_autopilot(True, tm_port)
    print(f"{len(sprawn_vehicles)} vehicles spawned.")


def create_traffic_manager(client):
    global tm_port
    tm = client.get_trafficmanager(tm_port)
    tm.set_synchronous_mode(True)
    tm.set_global_distance_to_leading_vehicle(1.0)
    tm.global_percentage_speed_difference(0)
    return tm


def set_weather(world):
    """
    Randomly choose one of your preferred weather presets.
    """
    global weather_options
    weather = random.randint(0, len(weather_options) - 1)
    world.set_weather(weather_options[14])
    print("Weather set to {}".format(weather))


def create_world(client):
    world = client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 FPS sim
    world.apply_settings(settings)
    return world


def connect_carla_and_create_client():
    client = carla.Client('localhost', 2000)
    client.set_timeout(60.0)
    return client


def main():
    client = connect_carla_and_create_client()

    world = create_world(client)

    set_weather(world)

    tm = create_traffic_manager(client)

    create_sprawn_vehicles(world)

    ego_vehicle = create_ego_vehicle(world)

    camera_rgb = create_rgb_camera(world, ego_vehicle)

    model = load_lanesegnet(model_path)

    try:
        warmup_world(world)

        listen_rgb_camera(camera_rgb)

        print("Starting visualization loop.")
        print("q / ESC  : quit")
        print("e        : change weather")
        print("m        : change map")

        while True:
            world.tick()

            frame = latest_image["data"]

            if frame is not None:
                frame = apply_lanesegnet_on_frame(frame, model)
                cv2.imshow("Lane detection (autopilot, q/ESC to quit, w weather, m map)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27: break
            elif key == ord('e'): change_weather(world)
            elif key == ord('m'):
                world, camera_rgb, ego_vehicle = change_map(camera_rgb)



    except Exception as e:
        print("Error in Main try-except block: ",e)
    finally:
        destroy_camera(camera_rgb)
        destroy_vehicles()
        cv2.destroyAllWindows()

        print("Clean shutdown complete.")


if __name__ == "__main__":
    main()
