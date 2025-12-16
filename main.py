from config import tg_bot_token
import os
import time
from aiogram import Bot, Dispatcher, types
from aiogram.utils import executor
import asyncio
import numpy as np
import threading
import traceback
from time import perf_counter
from skimage.color import rgb2gray
from io import BytesIO
import sqlite3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.util import img_as_float
from skimage import color
from numba import njit
from skimage.io import imread
from skimage.filters import threshold_otsu
from skimage.segmentation import slic
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton

try:
    import torch 
except Exception:
    torch = None

try:
    import torchvision  
except Exception:
    torchvision = None

try:
    from transformers import (  
        AutoImageProcessor,
        SegformerForSemanticSegmentation,
        UperNetForSemanticSegmentation,
        Mask2FormerForUniversalSegmentation,
    )
except Exception:
    AutoImageProcessor = None
    SegformerForSemanticSegmentation = None
    UperNetForSemanticSegmentation = None
    Mask2FormerForUniversalSegmentation = None

try:
    import psutil 
except Exception:
    psutil = None

try:
    from PIL import Image  
except Exception:
    Image = None

bot = Bot(token=tg_bot_token)
dp = Dispatcher(bot)

first_image = None
second_image = None
segmentation_method = None
n_clusters = 10
metric = "euclidean"

initial_kb = InlineKeyboardMarkup(row_width=2)
initial_kb.add(
    InlineKeyboardButton("Сегментация", callback_data="segmentation"),
    InlineKeyboardButton("Сравнение изображений", callback_data="comparison"),
    InlineKeyboardButton("Узнать количество токенов", callback_data="check_tokens"),
    InlineKeyboardButton("Ввести код", callback_data="enter_code")
)


@dp.callback_query_handler(lambda call: call.data == "enter_code")
async def enter_code(call: types.CallbackQuery):
    await call.message.answer("Пожалуйста, введите код командой: /kod <секретный код>")
    await call.answer()


comparison_kb = InlineKeyboardMarkup(row_width=1)
comparison_kb.add(InlineKeyboardButton("Евклидово расстояние", callback_data="euclidean_comparison"))
comparison_kb.add(InlineKeyboardButton("Назад", callback_data="back_to_start"))

operation_type = None
waiting_for_second_image = False

method_kb = InlineKeyboardMarkup(row_width=2)
method_kb.add(
    InlineKeyboardButton("K-means", callback_data="kmeans"),
    InlineKeyboardButton("Otsu", callback_data="otsu"),
    InlineKeyboardButton("SLIC", callback_data="slic"),
    InlineKeyboardButton("Threshold", callback_data="threshold"),
    InlineKeyboardButton("Узнать количество токенов ", callback_data="check_tokens")
)
method_kb.add(
    InlineKeyboardButton("DeepLabV3", callback_data="dl_deeplabv3_resnet50"),
    InlineKeyboardButton("LR-ASPP", callback_data="dl_lraspp_mobilenet_v3_large"),
    InlineKeyboardButton("UPerNet Swin-T", callback_data="dl_upernet_swin_tiny"),
    InlineKeyboardButton("SegFormer-B0", callback_data="dl_segformer_b0_ade"),
    InlineKeyboardButton("Mask2Former", callback_data="dl_mask2former_swin_small_ade"),
)
method_kb.add(InlineKeyboardButton("Назад", callback_data="back_to_initial"))


SEGMENTATION_METHOD_TITLES = {
    "kmeans": "K-means",
    "otsu": "Otsu",
    "slic": "SLIC",
    "threshold": "Threshold",
    "dl_deeplabv3_resnet50": "DeepLabV3",
    "dl_lraspp_mobilenet_v3_large": "LR-ASPP",
    "dl_upernet_swin_tiny": "UPerNet Swin-Tiny",
    "dl_segformer_b0_ade": "SegFormer-B0",
    "dl_mask2former_swin_small_ade": "Mask2Former",
}


DL_MODEL_SPECS = {
    "dl_deeplabv3_resnet50": {
        "family": "torchvision",
        "id": "deeplabv3_resnet50",
    },
    "dl_lraspp_mobilenet_v3_large": {
        "family": "torchvision",
        "id": "lraspp_mobilenet_v3_large",
    },
    "dl_upernet_swin_tiny": {
        "family": "hf",
        "id": "openmmlab/upernet-swin-tiny",
    },
    "dl_segformer_b0_ade": {
        "family": "hf",
        "id": "nvidia/segformer-b0-finetuned-ade-512-512",
    },
    "dl_mask2former_swin_small_ade": {
        "family": "hf",
        "id": "facebook/mask2former-swin-small-ade-semantic",
    },
}


_DL_CACHE = {}
_DL_LOCK = threading.Lock()


def _process_rss_mb():
    if psutil is None:
        return None
    try:
        p = psutil.Process(os.getpid())
        return p.memory_info().rss / (1024 ** 2)
    except Exception:
        return None


def _cuda_reset_peaks(device):
    if torch is None:
        return
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _cuda_peak_alloc_reserved_mb(device):
    if torch is None:
        return None, None
    if device.type != "cuda":
        return None, None
    alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    return alloc, reserved


def _torch_device_and_precision():
    if torch is None:
        return None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = "fp16" if device.type == "cuda" else "fp32"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device, precision


def _load_dl_assets(method_key):
    if method_key not in DL_MODEL_SPECS:
        raise RuntimeError("Unknown DL method")
    spec = DL_MODEL_SPECS[method_key]

    if torch is None:
        raise RuntimeError("torch не установлен")

    device, precision = _torch_device_and_precision()
    if device is None:
        raise RuntimeError("torch device init failed")

    with _DL_LOCK:
        cache_key = (method_key, str(device), precision)
        if cache_key in _DL_CACHE:
            return _DL_CACHE[cache_key]

        assets = {"device": device, "precision": precision}

        if spec["family"] == "torchvision":
            if torchvision is None:
                raise RuntimeError("torchvision не установлен")

            if spec["id"] == "deeplabv3_resnet50":
                weights = torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
                model = torchvision.models.segmentation.deeplabv3_resnet50(weights=weights)
                preprocess = weights.transforms()
            elif spec["id"] == "lraspp_mobilenet_v3_large":
                weights = torchvision.models.segmentation.LRASPP_MobileNet_V3_Large_Weights.DEFAULT
                model = torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=weights)
                preprocess = weights.transforms()
            else:
                raise RuntimeError("Unknown torchvision model")

            model.eval().to(device)
            if device.type == "cuda" and precision == "fp16":
                model = model.half()

            assets.update({"model": model, "preprocess": preprocess, "family": "torchvision"})

        elif spec["family"] == "hf":
            if AutoImageProcessor is None:
                raise RuntimeError("transformers не установлен")

            processor = AutoImageProcessor.from_pretrained(spec["id"])

            if spec["id"].startswith("openmmlab/upernet"):
                if UperNetForSemanticSegmentation is None:
                    raise RuntimeError("transformers (UperNet) не установлен")
                model = UperNetForSemanticSegmentation.from_pretrained(spec["id"])
            elif spec["id"].startswith("nvidia/segformer"):
                if SegformerForSemanticSegmentation is None:
                    raise RuntimeError("transformers (Segformer) не установлен")
                model = SegformerForSemanticSegmentation.from_pretrained(spec["id"])
            elif spec["id"].startswith("facebook/mask2former"):
                if Mask2FormerForUniversalSegmentation is None:
                    raise RuntimeError("transformers (Mask2Former) не установлен")
                model = Mask2FormerForUniversalSegmentation.from_pretrained(spec["id"])
            else:
                raise RuntimeError("Unknown HF model")

            model.eval().to(device)
            if device.type == "cuda" and precision == "fp16":
                model = model.half()

            assets.update({"model": model, "processor": processor, "family": "hf"})
        else:
            raise RuntimeError("Unknown model family")

        _DL_CACHE[cache_key] = assets
        return assets


def _dl_segment_image(image, method_key):
    if torch is None:
        raise RuntimeError("torch не установлен")

    assets = _load_dl_assets(method_key)
    device = assets["device"]
    precision = assets["precision"]
    model = assets["model"]

    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    if image.shape[-1] == 4:
        image = image[..., :3]

    if Image is None:
        raise RuntimeError("PIL (pillow) не установлен")

    pil = Image.fromarray(image.astype(np.uint8))
    h, w = pil.size[1], pil.size[0]

    rss_before = _process_rss_mb()

    if device.type == "cuda":
        _cuda_reset_peaks(device)
        torch.cuda.synchronize(device)

    t_pre0 = perf_counter()
    if assets["family"] == "torchvision":
        x = assets["preprocess"](pil)
        x = x.unsqueeze(0)
        if device.type == "cuda" and precision == "fp16":
            x = x.to(device=device, dtype=torch.float16)
        else:
            x = x.to(device=device, dtype=torch.float32)
    else:
        inputs = assets["processor"](images=pil, return_tensors="pt")
        x = inputs["pixel_values"]
        if device.type == "cuda" and precision == "fp16":
            x = x.to(device=device, dtype=torch.float16)
        else:
            x = x.to(device=device, dtype=torch.float32)
    t_pre1 = perf_counter()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_inf0 = perf_counter()
    with torch.inference_mode():
        if assets["family"] == "torchvision":
            out = model(x)
            logits = out["out"]
            pred = logits.argmax(dim=1)
        else:
            outputs = model(pixel_values=x)
            if hasattr(assets["processor"], "post_process_semantic_segmentation"):
                pred_list = assets["processor"].post_process_semantic_segmentation(
                    outputs, target_sizes=[(h, w)]
                )
                pred = pred_list[0].unsqueeze(0).to(device)
            else:
                logits = outputs.logits
                logits = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                pred = logits.argmax(dim=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_inf1 = perf_counter()

    t_post0 = perf_counter()
    mask = pred[0].detach().to("cpu").to(torch.int64).numpy()
    t_post1 = perf_counter()

    gpu_alloc, gpu_reserved = _cuda_peak_alloc_reserved_mb(device)
    rss_after = _process_rss_mb()

    metrics = {
        "device": str(device),
        "precision": precision,
        "t_pre_s": t_pre1 - t_pre0,
        "t_infer_s": t_inf1 - t_inf0,
        "t_post_s": t_post1 - t_post0,
        "cpu_rss_before_mb": rss_before,
        "cpu_rss_after_mb": rss_after,
        "gpu_peak_alloc_mb": gpu_alloc,
        "gpu_peak_reserved_mb": gpu_reserved,
    }
    return mask, metrics

metric_kb = InlineKeyboardMarkup(row_width=2)
metric_kb.add(
    InlineKeyboardButton("Euclidean", callback_data="euclidean"),
    InlineKeyboardButton("Manhattan", callback_data="manhattan"),
    InlineKeyboardButton("Chebyshev", callback_data="chebyshev"),
    InlineKeyboardButton("Cosine", callback_data="cosine")
)
metric_kb.add(InlineKeyboardButton("Назад", callback_data="back_to_method"))


@dp.callback_query_handler(lambda call: call.data == "back_to_initial")
async def back_to_initial(call: types.CallbackQuery):
    await call.message.answer("Что хотите сделать дальше?", reply_markup=initial_kb)
    await call.answer()


clusters_kb = InlineKeyboardMarkup(row_width=2)
clusters_kb.add(
    InlineKeyboardButton("3 кластера", callback_data="clusters_3"),
    InlineKeyboardButton("5 кластеров", callback_data="clusters_5"),
    InlineKeyboardButton("10 кластеров", callback_data="clusters_10"),
    InlineKeyboardButton("15 кластеров", callback_data="clusters_15"),
    InlineKeyboardButton("Указать самому", callback_data="clusters_custom")
)
clusters_kb.add(InlineKeyboardButton("Назад", callback_data="back_to_metric"))

comparison_method_kb = InlineKeyboardMarkup(row_width=1)
comparison_method_kb.add(
    InlineKeyboardButton("Евклидово расстояние", callback_data="euclidean_comparison"),
    InlineKeyboardButton("Назад", callback_data="back_to_operation")
)

comparison_method = None


def init_db():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY,
            tokens INTEGER,
            name TEXT
        )
    ''')
    conn.commit()
    conn.close()


def reset_users_db():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM users")
    conn.commit()
    conn.close()


def get_tokens(user_id):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("SELECT tokens FROM users WHERE user_id=?", (user_id,))
    result = cursor.fetchone()
    if result is None:
        tokens = INITIAL_TOKENS
        cursor.execute("INSERT INTO users (user_id, tokens) VALUES (?, ?)", (user_id, tokens))
        conn.commit()
    else:
        tokens = result[0]
    conn.close()
    return tokens


def update_tokens(user_id, tokens):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("UPDATE users SET tokens=? WHERE user_id=?", (tokens, user_id))
    conn.commit()
    conn.close()


init_db()


@njit
def custom_kmeans(pixels, original_shape, n_clusters=3, metric_code=0, max_iter=100):
    num_pixels, num_features = pixels.shape
    initial_indices = select_initial_indices(num_pixels, n_clusters)
    centroids = pixels[initial_indices].copy()

    labels = np.zeros(num_pixels, dtype=np.int64)

    for _ in range(max_iter):
        for i in range(num_pixels):
            min_dist = compute_distance(pixels[i], centroids[0], metric_code)
            labels[i] = 0
            for j in range(1, n_clusters):
                dist = compute_distance(pixels[i], centroids[j], metric_code)
                if dist < min_dist:
                    min_dist = dist
                    labels[i] = j

        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(n_clusters, dtype=np.int64)

        for i in range(num_pixels):
            new_centroids[labels[i]] += pixels[i]
            counts[labels[i]] += 1

        for j in range(n_clusters):
            if counts[j] > 0:
                new_centroids[j] /= counts[j]
            else:
                new_centroids[j] = centroids[j]

        converged = True
        for j in range(n_clusters):
            if np.abs(centroids[j] - new_centroids[j]).max() > 1e-6:
                converged = False
                break

        if converged:
            break

        centroids = new_centroids.copy()

    segmented_pixels = np.zeros_like(pixels)
    for i in range(num_pixels):
        segmented_pixels[i] = centroids[labels[i]]

    return segmented_pixels.reshape(original_shape), labels


np.random.seed(42)


@njit
def compute_distance(pixel, centroid, metric_code):
    if metric_code == 0:
        distance = 0.0
        for i in range(len(pixel)):
            diff = pixel[i] - centroid[i]
            distance += diff * diff
        return np.sqrt(distance)

    elif metric_code == 1:
        distance = 0.0
        for i in range(len(pixel)):
            distance += abs(pixel[i] - centroid[i])
        return distance

    elif metric_code == 2:
        max_diff = 0.0
        for i in range(len(pixel)):
            diff = abs(pixel[i] - centroid[i])
            if diff > max_diff:
                max_diff = diff
        return max_diff

    elif metric_code == 3:
        dot_product = 0.0
        norm_pixel_sq = 0.0
        norm_centroid_sq = 0.0

        for i in range(len(pixel)):
            p_i = pixel[i]
            c_i = centroid[i]
            dot_product += p_i * c_i
            norm_pixel_sq += p_i * p_i
            norm_centroid_sq += c_i * c_i

        if norm_pixel_sq == 0.0 or norm_centroid_sq == 0.0:
            return 1.0

        cos_sim = dot_product / np.sqrt(norm_pixel_sq * norm_centroid_sq)

        if cos_sim > 1.0:
            cos_sim = 1.0
        elif cos_sim < -1.0:
            cos_sim = -1.0

        return 1.0 - cos_sim

    else:
        return 0.0


@njit
def select_initial_indices(num_pixels, n_clusters):
    indices = np.empty(n_clusters, dtype=np.int64)

    for i in range(n_clusters):
        while True:
            idx = np.random.randint(0, num_pixels)
            unique = True
            for j in range(i):
                if indices[j] == idx:
                    unique = False
                    break
            if unique:
                indices[i] = idx
                break

    return indices


def set_user_name(user_id, name):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("UPDATE users SET name=? WHERE user_id=?", (name, user_id))
    conn.commit()
    conn.close()


def get_user_name(user_id):
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM users WHERE user_id=?", (user_id,))
    result = cursor.fetchone()
    conn.close()
    return result[0] if result else None


def otsu_segmentation(image):
    grayscale = color.rgb2gray(image)
    threshold = threshold_otsu(grayscale)
    binary = grayscale > threshold
    return binary


@dp.callback_query_handler(lambda call: call.data == "check_tokens")
async def check_tokens(call: types.CallbackQuery):
    user_id = call.from_user.id
    tokens = get_tokens(user_id)
    await call.message.answer(f"У вас осталось {tokens} токенов.")
    await call.message.answer("Выберите, что хотите сделать:", reply_markup=initial_kb)
    await call.answer()


def threshold_segmentation(image, threshold=128):
    if image.ndim == 3:
        image = rgb2gray(image) * 255
    binary_image = np.where(image > threshold, 255, 0).astype(np.uint8)
    return binary_image


def slic_segmentation(image, n_segments=100):
    segments = slic(image, n_segments=n_segments, compactness=10, sigma=1)
    return segments


@dp.message_handler(content_types=['document'])
async def handle_document(message: types.Message):
    if message.document.mime_type.startswith("image/"):
        await message.answer("Пожалуйста, отправьте изображение как 'Фото', а не как 'Файл'.")
    else:
        await message.answer("Этот файл не является изображением. Пожалуйста, загрузите изображение как 'Фото'.")


@dp.message_handler(commands=['start'])
async def start_command(message: types.Message):
    user_id = message.from_user.id
    user_name = get_user_name(user_id)

    if user_name is None:
        await message.answer(
            "Привет! Я бот для сегментации и сравнения изображений.\n"
            "Напишите ваше имя одним сообщением, чтобы начать."
        )
    else:
        await message.answer(f"С возвращением, <b>{user_name}</b>!", parse_mode="HTML")
        await message.answer(
            "Выберите, что хотите сделать:\n"
            "Сегментация — 1 токен за обработку\n"
            "Сравнение — 2 токена\n\n"
            "Токены: /tokens\n"
            "Пополнение: /kod <код>",
            reply_markup=initial_kb,
        )


@dp.callback_query_handler(lambda call: call.data in ["segmentation", "comparison"])
async def choose_operation(call: types.CallbackQuery):
    global operation_type
    operation_type = call.data

    if operation_type == "segmentation":
        await call.message.answer("Выбери метод сегментации:", reply_markup=method_kb)
    elif operation_type == "comparison":
        await call.message.answer("Выберите метод сравнения изображений:", reply_markup=comparison_method_kb)
    await call.answer()


@dp.callback_query_handler(lambda call: call.data == "euclidean_comparison")
async def choose_comparison_method(call: types.CallbackQuery):
    global comparison_method
    comparison_method = call.data
    await call.message.answer("Выбран метод сравнения: Евклидово расстояние. Стоимость сравнения: 2 токена.")
    await call.message.answer("Теперь загрузите первое изображение для сравнения.")
    await call.answer()


@dp.callback_query_handler(lambda call: call.data == "back_to_operation")
async def back_to_operation(call: types.CallbackQuery):
    await call.message.answer("Выберите, что хотите сделать:", reply_markup=initial_kb)
    await call.answer()


@dp.message_handler(lambda message: operation_type == "comparison", content_types=['photo'])
async def handle_image_comparison(message: types.Message):
    global first_image, second_image, comparison_method, operation_type, waiting_for_second_image

    if operation_type == "comparison" and comparison_method == "euclidean_comparison":
        if first_image is None:
            await message.answer("Первое изображение получено. Теперь загрузите второе изображение для сравнения.")
            file = await bot.get_file(message.photo[-1].file_id)
            file_path = file.file_path
            downloaded_file = await bot.download_file(file_path)
            first_image = imread(BytesIO(downloaded_file.read()))
            waiting_for_second_image = True
        elif waiting_for_second_image:
            await message.answer("Второе изображение получено. Выполняю сравнение...")

            file = await bot.get_file(message.photo[-1].file_id)
            file_path = file.file_path
            downloaded_file = await bot.download_file(file_path)
            second_image = imread(BytesIO(downloaded_file.read()))

            try:
                if first_image.shape != second_image.shape:
                    raise ValueError("Изображения должны быть одинакового размера для вычисления Евклидова расстояния.")

                distance = euclidean_distance(first_image, second_image)
                threshold = 1000
                similarity = "похожи" if distance < threshold else "не похожи"

                tokens = get_tokens(message.from_user.id)
                if tokens >= 2:
                    update_tokens(message.from_user.id, tokens - 2)
                    remaining_tokens = get_tokens(message.from_user.id)
                    await message.answer(
                        f"Евклидово расстояние: {distance:.2f}\nИзображения {similarity}.\nОсталось токенов: {remaining_tokens}")
                else:
                    await message.answer("У вас недостаточно токенов для выполнения сравнения.")

            except ValueError as ve:
                await message.answer(f"Ошибка: {str(ve)}")
                tokens = get_tokens(message.from_user.id)
                update_tokens(message.from_user.id, tokens + 2)
            except Exception as e:
                await message.answer(f"Произошла ошибка при сравнении изображений: {str(e)}")
                tokens = get_tokens(message.from_user.id)
                update_tokens(message.from_user.id, tokens + 2)

            first_image = None
            second_image = None
            waiting_for_second_image = False

            await message.answer("Что хотите сделать дальше?", reply_markup=initial_kb)
    else:
        await message.answer("Сначала выберите метод сравнения.")


async def reset_images():
    global first_image, second_image
    first_image = None
    second_image = None


def euclidean_distance(image1, image2):
    if image1.shape != image2.shape:
        raise ValueError("Изображения должны быть одинакового размера для вычисления Евклидова расстояния.")

    image1_flat = image1.flatten()
    image2_flat = image2.flatten()
    distance = np.sqrt(np.sum((image1_flat - image2_flat) ** 2))
    return distance


@dp.message_handler(commands=['help'])
async def help_command(message: types.Message):
    help_text = (
        "Команды:\n\n"
        "/start - Запуск бота и выбор действия.\n"
        "/help - Показать это сообщение.\n"
        "/tokens - Узнать количество доступных токенов.\n"
        "/kod <код> - Пополнить баланс токенов секретным кодом.\n"
        "/clusters <2-20> - Указать количество кластеров для K-means.\n\n"
        "Сегментация (1 токен за обработку):\n"
        "- K-means (метрика: Euclidean/Manhattan/Chebyshev/Cosine; кластеры 3/5/10/15 или /clusters)\n"
        "- Otsu\n"
        "- SLIC\n"
        "- Threshold\n"
        "- DeepLabV3\n"
        "- LR-ASPP\n"
        "- UPerNet Swin-Tiny\n"
        "- SegFormer-B0\n"
        "- Mask2Former\n\n"
        "Сравнение изображений:\n"
        "- Евклидово расстояние (2 токена)\n\n"
        "Как пользоваться:\n"
        "1) /start\n"
        "2) выберите действие и метод\n"
        "3) отправьте изображение как Фото"
    )
    await message.reply(help_text)


async def set_name(message: types.Message):
    user_id = message.from_user.id
    name = message.text.strip()
    set_user_name(user_id, name)
    await message.answer(f"Рад знакомству, <b>{name}</b>!", parse_mode="HTML")
    await message.answer("Выберите, что хотите сделать:", reply_markup=initial_kb)
    dp.unregister_message_handler(set_name, state="awaiting_name")


@dp.message_handler(lambda message: get_user_name(message.from_user.id) is None)
async def get_name(message: types.Message):
    user_id = message.from_user.id
    user_name = message.text.strip()
    set_user_name(user_id, user_name)
    await message.answer(f"Рад познакомиться, <b>{user_name}</b>!", parse_mode="HTML")
    await message.answer("Выберите, что хотите сделать:", reply_markup=initial_kb)


@dp.callback_query_handler(
    lambda call: call.data in [
        "kmeans",
        "otsu",
        "slic",
        "threshold",
        "dl_deeplabv3_resnet50",
        "dl_lraspp_mobilenet_v3_large",
        "dl_upernet_swin_tiny",
        "dl_segformer_b0_ade",
        "dl_mask2former_swin_small_ade",
    ]
)
async def set_segmentation_method(call: types.CallbackQuery):
    global segmentation_method
    user_id = call.from_user.id
    tokens = get_tokens(user_id)
    segmentation_method = call.data

    title = SEGMENTATION_METHOD_TITLES.get(segmentation_method, segmentation_method)
    await call.message.answer(f"Выбран метод {title}. У вас осталось {tokens} токенов.")

    if segmentation_method == "kmeans":
        await call.message.answer("Выберите метрику для метода K-средних:", reply_markup=metric_kb)
    elif tokens > 0:
        await call.message.answer("Теперь отправь изображение для сегментации.")
    else:
        await call.message.answer("У вас недостаточно токенов для обработки. Введите секретный пароль для пополнения.")

    await call.answer()


@dp.callback_query_handler(lambda call: call.data in ["euclidean", "manhattan", "chebyshev", "cosine"])
async def set_metric(call: types.CallbackQuery):
    global metric
    metric = call.data
    await call.message.answer(f"Метрика установлена на {metric}. Теперь выбери количество кластеров:",
                              reply_markup=clusters_kb)
    await call.answer()


@dp.callback_query_handler(lambda call: call.data.startswith("clusters_"))
async def set_clusters_inline(call: types.CallbackQuery):
    global n_clusters
    if call.data == "clusters_custom":
        await call.message.answer("Пожалуйста, укажи количество кластеров командой /clusters <число>.")
    else:
        n_clusters = int(call.data.split("_")[1])
        await call.message.answer(
            f"Количество кластеров установлено на {n_clusters}. Теперь отправь изображение для сегментации.")
    await call.answer()


@dp.callback_query_handler(lambda call: call.data == "back_to_method")
async def back_to_method(call: types.CallbackQuery):
    await call.message.answer("Выбери метод сегментации:", reply_markup=method_kb)
    await call.answer()


@dp.callback_query_handler(lambda call: call.data == "back_to_metric")
async def back_to_metric(call: types.CallbackQuery):
    await call.message.answer("Выбери метрику для метода K-средних:", reply_markup=metric_kb)
    await call.answer()


@dp.callback_query_handler(lambda call: call.data == "back_to_metric")
async def back_to_metric(call: types.CallbackQuery):
    await call.message.answer("Выбери количество кластеров:", reply_markup=clusters_kb)
    await call.answer()


# Установка количества кластеров вручную
@dp.message_handler(commands=['clusters'])
async def set_clusters(message: types.Message):
    global n_clusters
    try:
        n_clusters = int(message.get_args())
        if 2 <= n_clusters <= 20:
            await message.answer(f"Количество кластеров установлено на {n_clusters}. Теперь отправь изображение.")
        else:
            await message.answer("Количество кластеров должно быть от 2 до 20. Попробуй снова.")
    except ValueError:
        await message.answer("Пожалуйста, укажи количество кластеров в формате /clusters <число>.")


# Функция для сохранения и возврата цветного сегментированного изображения
def save_segmented_image_only(segmented, cmap="plasma"):
    buf = BytesIO()
    plt.imsave(buf, segmented, format="png", cmap=cmap, dpi=300)
    buf.seek(0)
    return buf


# Количество токенов, выдаваемых новому пользователю
INITIAL_TOKENS = 10
SECRET_PASSWORD = "Матвей"


# Проверка токенов перед обработкой
async def check_tokens(user_id):
    tokens = get_tokens(user_id)
    if tokens > 0:
        update_tokens(user_id, tokens - 1)
        return True
    else:
        await bot.send_message(user_id,
                               "У вас недостаточно токенов для обработки. Введите секретный пароль для пополнения.")
        return False


# Обработка команды для проверки количества токенов
@dp.message_handler(commands=['tokens'])
async def check_user_tokens(message: types.Message):
    user_id = message.from_user.id
    tokens = get_tokens(user_id)
    await message.reply(f"У вас осталось {tokens} токенов.")
    await message.answer("Выберите, что хотите сделать:", reply_markup=initial_kb)


# Команда для пополнения токенов с использованием секретного пароля
@dp.message_handler(commands=['kod'])
async def recharge_tokens(message: types.Message):
    password = message.get_args()
    user_id = message.from_user.id

    if password == SECRET_PASSWORD:
        tokens = get_tokens(user_id) + 10
        update_tokens(user_id, tokens)
        await message.reply(f"Токены успешно пополнены! У вас на счету теперь {tokens} токенов. ❤️")
        await message.answer("Выберите, что хотите сделать:", reply_markup=initial_kb)


@dp.message_handler(commands=['reset_users'])
async def reset_users(message: types.Message):
    password = message.get_args()
    if password != SECRET_PASSWORD:
        await message.reply("Неверный код.")
        return

    reset_users_db()
    await message.reply("База пользователей очищена.")
    await message.answer("Выберите, что хотите сделать:", reply_markup=initial_kb)


# Установка типа операции при выборе сегментации
@dp.callback_query_handler(lambda call: call.data == "segmentation")
async def set_segmentation(call: types.CallbackQuery):
    global operation_type
    operation_type = "segmentation"
    await call.message.answer("Выберите метод сегментации:", reply_markup=method_kb)


# Установка типа операции при выборе сравнения
@dp.callback_query_handler(lambda call: call.data == "comparison")
async def set_comparison(call: types.CallbackQuery):
    global operation_type
    operation_type = "comparison"
    await call.message.answer("Выберите метод сравнения изображений:", reply_markup=comparison_method_kb)


# Обработка изображения с тайм-аутом и добавлением метода Threshold
@dp.message_handler(lambda message: operation_type == "segmentation", content_types=['photo'])
async def handle_image(message: types.Message):
    global segmentation_method, operation_type
    if operation_type == "segmentation":
        user_id = message.from_user.id

        tokens = get_tokens(user_id)

        if tokens <= 0:
            await message.answer("У вас недостаточно токенов для обработки. Введите секретный пароль для пополнения.")
            return

        if segmentation_method not in [
            "otsu",
            "slic",
            "threshold",
            "kmeans",
            "dl_deeplabv3_resnet50",
            "dl_lraspp_mobilenet_v3_large",
            "dl_upernet_swin_tiny",
            "dl_segformer_b0_ade",
            "dl_mask2former_swin_small_ade",
        ]:
            await message.answer("Сначала выбери метод сегментации.")
            return

        title = SEGMENTATION_METHOD_TITLES.get(segmentation_method, segmentation_method)
        await message.answer(
            f"Изображение успешно получено. Начинаю обработку методом {title}...")

        try:
            start_time = time.time()

            file = await bot.get_file(message.photo[-1].file_id)
            file_path = file.file_path
            downloaded_file = await bot.download_file(file_path)
            image = imread(BytesIO(downloaded_file.read()))

            if segmentation_method == "otsu":
                segmented_image = await asyncio.wait_for(asyncio.to_thread(otsu_segmentation, image), timeout=60)
                cmap = None
            elif segmentation_method == "slic":
                segmented_image = await asyncio.wait_for(asyncio.to_thread(slic_segmentation, image), timeout=60)
                cmap = None
            elif segmentation_method == "threshold":
                segmented_image = await asyncio.wait_for(
                    asyncio.to_thread(threshold_segmentation, image, threshold=128), timeout=60)
                cmap = "gray"
            elif segmentation_method == "kmeans":
                image = img_as_float(image)
                original_shape = image.shape
                pixels = image.reshape(-1, 3)

                metric_mapping = {
                    'euclidean': 0,
                    'manhattan': 1,
                    'chebyshev': 2,
                    'cosine': 3
                }
                metric_code = metric_mapping[metric]

                segmented_rgb, labels = await asyncio.wait_for(
                    asyncio.to_thread(custom_kmeans, pixels, original_shape, n_clusters, metric_code),
                    timeout=60
                )
                segmented_image = labels.reshape(original_shape[0], original_shape[1])
                cmap = "tab20"
            elif segmentation_method in DL_MODEL_SPECS:
                if torch is None:
                    raise RuntimeError("torch/torchvision/transformers не установлены для DL-сегментации")
                timeout_s = 300
                segmented_image, dl_metrics = await asyncio.wait_for(
                    asyncio.to_thread(_dl_segment_image, image, segmentation_method),
                    timeout=timeout_s
                )
                cmap = "tab20"
            else:
                raise RuntimeError("Неизвестный метод сегментации")

            end_time = time.time()
            processing_time = end_time - start_time

            caption_lines = [
                f"Результат сегментации методом {title}",
                f"Время обработки: {processing_time:.2f} секунд",
            ]

            if segmentation_method == "kmeans":
                caption_lines.append(f"Кластеры: {n_clusters}")
                caption_lines.append(f"Метрика: {metric}")

            if segmentation_method in DL_MODEL_SPECS:
                dev = dl_metrics.get("device")
                prec = dl_metrics.get("precision")
                t_pre = dl_metrics.get("t_pre_s")
                t_inf = dl_metrics.get("t_infer_s")
                t_post = dl_metrics.get("t_post_s")
                cpu_before = dl_metrics.get("cpu_rss_before_mb")
                cpu_after = dl_metrics.get("cpu_rss_after_mb")
                gpu_alloc = dl_metrics.get("gpu_peak_alloc_mb")
                gpu_res = dl_metrics.get("gpu_peak_reserved_mb")

                if dev is not None:
                    caption_lines.append(f"Device: {dev}")
                if prec is not None:
                    caption_lines.append(f"Precision: {prec}")
                if t_pre is not None:
                    caption_lines.append(f"Preprocess: {t_pre:.3f} s")
                if t_inf is not None:
                    caption_lines.append(f"Inference: {t_inf:.3f} s")
                if t_post is not None:
                    caption_lines.append(f"Postprocess: {t_post:.3f} s")
                if cpu_before is not None:
                    caption_lines.append(f"CPU RSS before: {cpu_before:.1f} MB")
                if cpu_after is not None:
                    caption_lines.append(f"CPU RSS after: {cpu_after:.1f} MB")
                if gpu_alloc is not None:
                    caption_lines.append(f"GPU peak alloc: {gpu_alloc:.1f} MB")
                if gpu_res is not None:
                    caption_lines.append(f"GPU peak reserved: {gpu_res:.1f} MB")

            result_buf_file = save_segmented_image_only(segmented_image, cmap=cmap)
            result_buf_comparison = BytesIO(result_buf_file.getvalue())

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
            fig.subplots_adjust(wspace=0.1, top=0.8, left=0.08, right=0.92, bottom=0.15)
            ax1.imshow(image, cmap='gray' if segmentation_method == "threshold" else None)
            ax1.set_title("Оригинальное изображение", fontsize=18, pad=15)
            ax1.axis("off")
            ax2.imshow(segmented_image, cmap=cmap)
            ax2.set_title("Сегментация", fontsize=18, pad=15)
            ax2.axis("off")

            comparison_buf = BytesIO()
            plt.savefig(comparison_buf, format="png", bbox_inches='tight', pad_inches=0)
            comparison_buf.seek(0)
            plt.close(fig)

            await bot.send_photo(
                message.chat.id,
                photo=comparison_buf,
                caption="\n".join(caption_lines)
            )

            result_buf_file.seek(0)
            await bot.send_document(message.chat.id,
                                    document=types.InputFile(result_buf_file, filename="segmented_image.png"))

            update_tokens(user_id, tokens - 1)
            tokens = get_tokens(user_id)
            await message.answer(f"Обработка завершена. Осталось токенов: {tokens}")

        except asyncio.TimeoutError:
            await message.answer(
                "Обработка изображения заняла слишком много времени и была прервана. Пожалуйста, попробуйте другое изображение.")
            update_tokens(user_id, tokens + 1)
        except Exception as e:
            await message.answer(f"Произошла ошибка при обработке изображения: {str(e)}")
            update_tokens(user_id, tokens + 1)

        await message.answer("Выберите метод сегментации:", reply_markup=method_kb)
    elif operation_type == "comparison":
        await message.answer("Сначала выберите метод сравнения.")
    else:
        await message.answer("Сначала выберите, что хотите сделать: сегментацию или сравнение.")


def view_users():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, tokens, name FROM users")
    users = cursor.fetchall()
    conn.close()
    for user in users:
        print(f"User ID: {user[0]}, Tokens: {user[1]}, Name: {user[2]}")


view_users()

# Подключаемся к базе данных
# conn = sqlite3.connect("users.db")
# cursor = conn.cursor()

# Очистка всех данных в таблице
# cursor.execute("DELETE FROM users;")
# conn.commit()

# Закрываем соединение
# conn.close()

if __name__ == '__main__':
    executor.start_polling(dp)
