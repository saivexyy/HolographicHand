import cv2
import mediapipe as mp
import os
import random
import math
import time
import traceback
import urllib.request
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

PNG_WIDTH = 400
PNG_HEIGHT = 400

# Distance of hologram from the hand.
# The PNG appears on the OPPOSITE side of the hand.
PNG_OFFSET = 400

PNG_FRAME_DELAY = 0.055

MAX_PARTICLES = 700
PARTICLES_PER_TIP = 2

PARTICLE_MIN_SPEED = 1.5
PARTICLE_MAX_SPEED = 4.0
PARTICLE_ATTRACTION = 0.06

WINDOW_NAME = "Holographic Hand"


# ============================================================
# PROJECT DIRECTORY
# ============================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ============================================================
# AUTOMATIC HAND LANDMARKER DOWNLOAD
# ============================================================

MODEL_PATH = os.path.join(
    SCRIPT_DIR,
    "hand_landmarker.task"
)

MODEL_URL = (
    "https://storage.googleapis.com/"
    "mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/"
    "hand_landmarker.task"
)


def get_model():

    if os.path.isfile(MODEL_PATH):

        try:

            if os.path.getsize(MODEL_PATH) > 100000:

                print(
                    "Hand Landmarker found:"
                )

                print(
                    MODEL_PATH
                )

                return MODEL_PATH

        except Exception:
            pass


    print()
    print("=" * 60)
    print("hand_landmarker.task is missing.")
    print("Downloading automatically...")
    print("=" * 60)
    print()


    try:

        urllib.request.urlretrieve(
            MODEL_URL,
            MODEL_PATH
        )

    except Exception as error:

        raise RuntimeError(
            "Could not download hand_landmarker.task.\n\n"
            + str(error)
        )


    if not os.path.isfile(MODEL_PATH):

        raise RuntimeError(
            "hand_landmarker.task download failed."
        )


    try:

        size = os.path.getsize(
            MODEL_PATH
        )

    except Exception:

        size = 0


    if size < 100000:

        try:
            os.remove(MODEL_PATH)
        except Exception:
            pass

        raise RuntimeError(
            "Downloaded hand_landmarker.task is invalid."
        )


    print(
        "Hand Landmarker downloaded successfully."
    )

    return MODEL_PATH


MODEL_PATH = get_model()


# ============================================================
# AUTOMATIC JELLYFISH FRAME FOLDER
# ============================================================

def find_frames_folder():

    direct = os.path.join(
        SCRIPT_DIR,
        "jellyfish_frames"
    )

    if os.path.isdir(direct):

        return direct


    search_locations = [

        SCRIPT_DIR,

        os.path.dirname(
            SCRIPT_DIR
        ),

        os.path.dirname(
            os.path.dirname(
                SCRIPT_DIR
            )
        )

    ]


    checked = set()


    for location in search_locations:

        location = os.path.abspath(
            location
        )

        if location in checked:
            continue

        checked.add(location)


        try:

            for root, dirs, files in os.walk(
                location
            ):

                if "jellyfish_frames" in dirs:

                    return os.path.join(
                        root,
                        "jellyfish_frames"
                    )

        except Exception:
            pass


    return None


FRAMES_FOLDER = find_frames_folder()


if FRAMES_FOLDER is None:

    raise RuntimeError(
        "jellyfish_frames folder was not found.\n\n"
        "Put the folder beside main.py."
    )


print()
print(
    "Jellyfish folder:"
)

print(
    FRAMES_FOLDER
)

print()


# ============================================================
# LOAD PNG FRAMES
# ============================================================

frame_files = []


try:

    for filename in os.listdir(
        FRAMES_FOLDER
    ):

        if filename.lower().endswith(
            (
                ".png",
                ".jpg",
                ".jpeg"
            )
        ):

            frame_files.append(
                filename
            )

except Exception as error:

    raise RuntimeError(
        "Could not read jellyfish_frames.\n\n"
        + str(error)
    )


frame_files.sort()


if not frame_files:

    raise RuntimeError(
        "No PNG/JPG frames were found inside "
        "jellyfish_frames."
    )


animation_frames = []


print(
    "Loading",
    len(frame_files),
    "animation frames..."
)


for filename in frame_files:

    path = os.path.join(
        FRAMES_FOLDER,
        filename
    )

    image = cv2.imread(
        path,
        cv2.IMREAD_UNCHANGED
    )

    if image is not None:

        animation_frames.append(
            image
        )


if not animation_frames:

    raise RuntimeError(
        "The jellyfish frames could not be loaded."
    )


print(
    "Loaded",
    len(animation_frames),
    "frames."
)

print()


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = (
    mp.tasks.vision.HandLandmarker
)

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

VisionRunningMode = (
    mp.tasks.vision.RunningMode
)


options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=VisionRunningMode.IMAGE,

    num_hands=2

)


# ============================================================
# HAND CONNECTIONS
# ============================================================

connections = [

    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    (0, 17)

]


# ============================================================
# PARTICLES
# ============================================================

particles = []


# ============================================================
# ANIMATION VARIABLES
# ============================================================

current_frame = 0
last_frame_time = time.time()


# ============================================================
# OPEN HAND DETECTION
# ============================================================

def is_open_hand(points):

    fingertips = [
        8,
        12,
        16,
        20
    ]

    joints = [
        6,
        10,
        14,
        18
    ]

    open_fingers = 0


    for tip, joint in zip(
        fingertips,
        joints
    ):

        if points[tip][1] < points[joint][1]:

            open_fingers += 1


    return open_fingers >= 3


# ============================================================
# CREATE PARTICLES
# ============================================================

def create_particles(
    x,
    y,
    target_x,
    target_y
):

    for _ in range(
        PARTICLES_PER_TIP
    ):

        dx = target_x - x
        dy = target_y - y


        distance = math.sqrt(
            dx * dx +
            dy * dy
        )


        if distance > 0:

            direction_x = (
                dx / distance
            )

            direction_y = (
                dy / distance
            )

        else:

            direction_x = 0
            direction_y = 0


        angle = random.uniform(
            -0.6,
            0.6
        )


        cos_a = math.cos(
            angle
        )

        sin_a = math.sin(
            angle
        )


        vx = (
            direction_x * cos_a
            -
            direction_y * sin_a
        )

        vy = (
            direction_x * sin_a
            +
            direction_y * cos_a
        )


        speed = random.uniform(
            PARTICLE_MIN_SPEED,
            PARTICLE_MAX_SPEED
        )


        particles.append({

            "x":
                x +
                random.uniform(
                    -3,
                    3
                ),

            "y":
                y +
                random.uniform(
                    -3,
                    3
                ),

            "vx":
                vx * speed,

            "vy":
                vy * speed,

            "target_x":
                target_x,

            "target_y":
                target_y,

            "life":
                random.randint(
                    25,
                    50
                ),

            "max_life":
                50,

            "size":
                random.randint(
                    2,
                    4
                )

        })


# ============================================================
# RESIZE PNG
# ============================================================

def resize_png(image):

    if image is None:
        return None


    return cv2.resize(

        image,

        (
            PNG_WIDTH,
            PNG_HEIGHT
        ),

        interpolation=cv2.INTER_AREA

    )


# ============================================================
# TRANSPARENT PNG OVERLAY
# ============================================================

def overlay_png(
    background,
    overlay,
    x,
    y
):

    if overlay is None:
        return background


    h, w = background.shape[:2]

    oh, ow = overlay.shape[:2]


    x1 = max(
        0,
        x
    )

    y1 = max(
        0,
        y
    )

    x2 = min(
        w,
        x + ow
    )

    y2 = min(
        h,
        y + oh
    )


    if x1 >= x2 or y1 >= y2:

        return background


    crop = overlay[

        y1 - y:
        y2 - y,

        x1 - x:
        x2 - x

    ]


    # --------------------------------------------------------
    # NORMAL 3-CHANNEL IMAGE
    # --------------------------------------------------------

    if crop.ndim == 3 and crop.shape[2] == 3:

        background[
            y1:y2,
            x1:x2
        ] = crop

        return background


    # --------------------------------------------------------
    # RGBA IMAGE
    # --------------------------------------------------------

    if crop.ndim == 3 and crop.shape[2] == 4:

        alpha = (

            crop[:, :, 3]
            .astype(
                np.float32
            )
            /
            255.0

        )


        alpha = alpha[:, :, None]


        foreground = (

            crop[:, :, :3]
            .astype(
                np.float32
            )

        )


        background_part = (

            background[
                y1:y2,
                x1:x2
            ]
            .astype(
                np.float32
            )

        )


        result = (

            foreground * alpha

            +

            background_part *
            (1.0 - alpha)

        )


        background[
            y1:y2,
            x1:x2
        ] = result.astype(
            np.uint8
        )


    return background


# ============================================================
# PNG POSITION
# ============================================================

def get_png_position(
    points,
    width,
    height
):

    # Palm center
    palm_x = int(

        (
            points[0][0]
            +
            points[5][0]
            +
            points[9][0]
            +
            points[13][0]
            +
            points[17][0]
        )
        /
        5

    )


    palm_y = int(

        (
            points[0][1]
            +
            points[5][1]
            +
            points[9][1]
            +
            points[13][1]
            +
            points[17][1]
        )
        /
        5

    )


    # --------------------------------------------------------
    # HAND RIGHT → PNG LEFT
    # HAND LEFT  → PNG RIGHT
    # --------------------------------------------------------

    if palm_x > width // 2:

        png_x = (

            palm_x
            -
            PNG_OFFSET
            -
            PNG_WIDTH

        )

    else:

        png_x = (

            palm_x
            +
            PNG_OFFSET

        )


    # Vertically centered with hand
    png_y = (

        palm_y
        -
        PNG_HEIGHT // 2

    )


    # Keep PNG inside screen
    png_x = max(

        0,

        min(
            png_x,
            width - PNG_WIDTH
        )

    )


    png_y = max(

        0,

        min(
            png_y,
            height - PNG_HEIGHT
        )

    )


    return (
        int(png_x),
        int(png_y)
    )


# ============================================================
# FIND WORKING CAMERA
# ============================================================

def open_camera():

    print()
    print("=" * 60)
    print("SEARCHING FOR CAMERA")
    print("=" * 60)
    print()


    # Windows DirectShow
    for index in [0, 1, 2]:

        print(
            "Trying camera",
            index,
            "..."
        )


        cam = cv2.VideoCapture(

            index,

            cv2.CAP_DSHOW

        )


        if not cam.isOpened():

            cam.release()

            continue


        # Give Windows time
        time.sleep(
            1
        )


        # Try reading a real frame
        success, test_frame = (
            cam.read()
        )


        if success and test_frame is not None:

            print()
            print(
                "Camera",
                index,
                "connected successfully."
            )

            print()

            cam.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                CAMERA_WIDTH
            )

            cam.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                CAMERA_HEIGHT
            )

            return cam


        cam.release()


    # Try default backend as fallback
    for index in [0, 1]:

        print(
            "Fallback camera test:",
            index
        )


        cam = cv2.VideoCapture(
            index
        )


        if not cam.isOpened():

            cam.release()

            continue


        time.sleep(
            1
        )


        success, test_frame = (
            cam.read()
        )


        if success and test_frame is not None:

            print()
            print(
                "Fallback camera connected."
            )

            print()

            return cam


        cam.release()


    raise RuntimeError(

        "No working camera was found.\n\n"

        "Make sure:\n"

        "1. Your webcam is connected.\n"

        "2. Windows Camera permission is enabled.\n"

        "3. Another application is not using the webcam."

    )


# ============================================================
# MAIN PROGRAM
# ============================================================

camera = None
detector = None


try:

    print()
    print("=" * 60)
    print("HOLOGRAPHIC HAND")
    print("=" * 60)
    print()


    # --------------------------------------------------------
    # MEDIAPIPE
    # --------------------------------------------------------

    print(
        "Starting MediaPipe..."
    )


    detector = (
        HandLandmarker.create_from_options(
            options
        )
    )


    print(
        "MediaPipe ready."
    )


    # --------------------------------------------------------
    # CAMERA
    # --------------------------------------------------------

    camera = open_camera()


    # --------------------------------------------------------
    # WINDOW
    # --------------------------------------------------------

    cv2.namedWindow(

        WINDOW_NAME,

        cv2.WINDOW_NORMAL

    )


    cv2.resizeWindow(

        WINDOW_NAME,

        CAMERA_WIDTH,

        CAMERA_HEIGHT

    )


    print(
        "Hologram started."
    )

    print(
        "Press Q to quit."
    )

    print()


    # ========================================================
    # MAIN LOOP
    # ========================================================

    while True:

        success, frame = camera.read()


        # ----------------------------------------------------
        # CAMERA FAILURE
        # ----------------------------------------------------

        if not success or frame is None:

            print()
            print(
                "ERROR: Camera stopped providing frames."
            )

            print(
                "Closing safely..."
            )

            break


        # ----------------------------------------------------
        # MIRROR CAMERA
        # ----------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )


        height, width = (
            frame.shape[:2]
        )


        gesture_active = False


        # ====================================================
        # MEDIAPIPE
        # ====================================================

        rgb = cv2.cvtColor(

            frame,

            cv2.COLOR_BGR2RGB

        )


        mp_image = mp.Image(

            image_format=
                mp.ImageFormat.SRGB,

            data=rgb

        )


        result = detector.detect(
            mp_image
        )


        # ====================================================
        # HAND PROCESSING
        # ====================================================

        if result.hand_landmarks:

            for hand in result.hand_landmarks:

                points = []


                # ------------------------------------------------
                # LANDMARKS
                # ------------------------------------------------

                for landmark in hand:

                    x = int(

                        landmark.x
                        *
                        width

                    )

                    y = int(

                        landmark.y
                        *
                        height

                    )


                    points.append(
                        (x, y)
                    )


                # ------------------------------------------------
                # SKELETON
                # ------------------------------------------------

                for a, b in connections:

                    cv2.line(

                        frame,

                        points[a],

                        points[b],

                        (255, 255, 255),

                        1,

                        cv2.LINE_AA

                    )


                # ------------------------------------------------
                # LANDMARK DOTS
                # ------------------------------------------------

                for i, point in enumerate(
                    points
                ):

                    if i in [
                        4,
                        8,
                        12,
                        16,
                        20
                    ]:

                        radius = 5

                    else:

                        radius = 3


                    cv2.circle(

                        frame,

                        point,

                        radius,

                        (255, 255, 255),

                        -1,

                        cv2.LINE_AA

                    )


                # ------------------------------------------------
                # OPEN HAND
                # ------------------------------------------------

                if is_open_hand(
                    points
                ):

                    gesture_active = True


                # =================================================
                # HOLOGRAM ACTIVE
                # =================================================

                if gesture_active:

                    # ------------------------------------------------
                    # PNG POSITION
                    # ------------------------------------------------

                    png_x, png_y = (
                        get_png_position(

                            points,

                            width,

                            height

                        )
                    )


                    # ------------------------------------------------
                    # PNG CENTER
                    # ------------------------------------------------

                    target_x = (

                        png_x
                        +
                        PNG_WIDTH // 2

                    )


                    target_y = (

                        png_y
                        +
                        PNG_HEIGHT // 2

                    )


                    # ------------------------------------------------
                    # ALL FIVE FINGERTIPS
                    # ------------------------------------------------

                    fingertips = [

                        points[4],
                        points[8],
                        points[12],
                        points[16],
                        points[20]

                    ]


                    # ------------------------------------------------
                    # PARTICLES FROM ALL 5 FINGERS
                    # ------------------------------------------------

                    for tip_x, tip_y in fingertips:

                        create_particles(

                            tip_x,
                            tip_y,

                            target_x,
                            target_y

                        )


                    # ------------------------------------------------
                    # ANIMATION
                    # ------------------------------------------------

                    now = time.time()


                    if (

                        now
                        -
                        last_frame_time

                        >=

                        PNG_FRAME_DELAY

                    ):

                        current_frame += 1


                        if (

                            current_frame
                            >=
                            len(
                                animation_frames
                            )

                        ):

                            current_frame = 0


                        last_frame_time = now


                    # ------------------------------------------------
                    # CURRENT FRAME
                    # ------------------------------------------------

                    hologram = resize_png(

                        animation_frames[
                            current_frame
                        ]

                    )


                    # =================================================
                    # HOLOGRAM GLOW
                    # =================================================

                    if hologram is not None:

                        if (

                            hologram.ndim == 3

                            and

                            hologram.shape[2] == 4

                        ):

                            alpha = (
                                hologram[:, :, 3]
                            )


                            mask = cv2.threshold(

                                alpha,

                                10,

                                255,

                                cv2.THRESH_BINARY

                            )[1]


                            glow = cv2.GaussianBlur(

                                mask,

                                (
                                    0,
                                    0
                                ),

                                12

                            )


                            gx1 = max(
                                0,
                                png_x
                            )

                            gy1 = max(
                                0,
                                png_y
                            )

                            gx2 = min(

                                width,

                                png_x +
                                PNG_WIDTH

                            )

                            gy2 = min(

                                height,

                                png_y +
                                PNG_HEIGHT

                            )


                            if (

                                gx2 > gx1
                                and
                                gy2 > gy1

                            ):

                                glow_crop = glow[

                                    gy1 - png_y:
                                    gy2 - png_y,

                                    gx1 - png_x:
                                    gx2 - png_x

                                ]


                                glow_image = np.ones(

                                    (
                                        gy2 - gy1,
                                        gx2 - gx1,
                                        3
                                    ),

                                    dtype=np.uint8

                                ) * 255


                                glow_alpha = (

                                    glow_crop
                                    .astype(
                                        np.float32
                                    )
                                    /
                                    255.0

                                )


                                glow_alpha = (
                                    glow_alpha[:, :, None]
                                )


                                glow_image = (

                                    glow_image
                                    .astype(
                                        np.float32
                                    )
                                    *
                                    glow_alpha

                                ).astype(
                                    np.uint8
                                )


                                frame[
                                    gy1:gy2,
                                    gx1:gx2
                                ] = cv2.addWeighted(

                                    frame[
                                        gy1:gy2,
                                        gx1:gx2
                                    ],

                                    1.0,

                                    glow_image,

                                    0.18,

                                    0

                                )


                        # =================================================
                        # DRAW HOLOGRAM
                        # =================================================

                        frame = overlay_png(

                            frame,

                            hologram,

                            png_x,

                            png_y

                        )


        # ====================================================
        # PARTICLE GLOW
        # ====================================================

        particle_glow = frame.copy()


        for particle in particles:

            px = int(
                particle["x"]
            )

            py = int(
                particle["y"]
            )


            if (

                0 <= px < width
                and
                0 <= py < height

            ):

                cv2.circle(

                    particle_glow,

                    (
                        px,
                        py
                    ),

                    particle["size"] * 4,

                    (255, 255, 255),

                    -1

                )


        particle_glow = cv2.GaussianBlur(

            particle_glow,

            (
                0,
                0
            ),

            8

        )


        frame = cv2.addWeighted(

            frame,

            1.0,

            particle_glow,

            0.30,

            0

        )


        # ====================================================
        # UPDATE PARTICLES
        # ====================================================

        for particle in particles[:]:

            dx = (

                particle["target_x"]
                -
                particle["x"]

            )


            dy = (

                particle["target_y"]
                -
                particle["y"]

            )


            distance = math.sqrt(

                dx * dx
                +
                dy * dy

            )


            if distance > 0:

                particle["vx"] += (

                    dx /
                    distance
                    *
                    PARTICLE_ATTRACTION

                )


                particle["vy"] += (

                    dy /
                    distance
                    *
                    PARTICLE_ATTRACTION

                )


            particle["x"] += (
                particle["vx"]
            )

            particle["y"] += (
                particle["vy"]
            )


            particle["life"] -= 1


            if particle["life"] <= 0:

                particles.remove(
                    particle
                )

                continue


            life = (

                particle["life"]
                /
                particle["max_life"]

            )


            size = max(

                1,

                int(

                    particle["size"]
                    *
                    life

                )

            )


            cv2.circle(

                frame,

                (

                    int(
                        particle["x"]
                    ),

                    int(
                        particle["y"]
                    )

                ),

                size,

                (255, 255, 255),

                -1,

                cv2.LINE_AA

            )


        # ====================================================
        # PARTICLE LIMIT
        # ====================================================

        if len(particles) > MAX_PARTICLES:

            particles = particles[
                -MAX_PARTICLES:
            ]


        # ====================================================
        # STATUS
        # ====================================================

        if gesture_active:

            status = "HOLOGRAM ACTIVE"

        else:

            status = "OPEN HAND"


        cv2.putText(

            frame,

            status,

            (
                20,
                40
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            (255, 255, 255),

            2,

            cv2.LINE_AA

        )


        cv2.putText(

            frame,

            "Q = QUIT",

            (
                20,
                height - 20
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (200, 200, 200),

            1,

            cv2.LINE_AA

        )


        # ====================================================
        # SHOW
        # ====================================================

        cv2.imshow(

            WINDOW_NAME,

            frame

        )


        key = (

            cv2.waitKey(1)
            &
            0xFF

        )


        if key == ord("q"):

            break


# ============================================================
# ERROR HANDLING
# ============================================================

except Exception as error:

    print()
    print("=" * 60)
    print("HOLOGRAPHIC HAND ERROR")
    print("=" * 60)
    print()
    print(
        str(error)
    )
    print()
    print("FULL ERROR:")
    print("-" * 60)

    traceback.print_exc()

    print()
    print("=" * 60)
    print("PROGRAM STOPPED")
    print("=" * 60)
    print()

    try:

        input(
            "Press ENTER to close..."
        )

    except Exception:
        pass


# ============================================================
# CLEANUP
# ============================================================

finally:

    try:

        if camera is not None:

            camera.release()

    except Exception:
        pass


    try:

        if detector is not None:

            detector.close()

    except Exception:
        pass


    try:

        cv2.destroyAllWindows()

    except Exception:
        pass
