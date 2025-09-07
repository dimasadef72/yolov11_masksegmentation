import rasterio
from rasterio.transform import from_origin
import numpy as np
import cv2

def save_as_geotiff(image, metadata, save_geotif_path):
    """
    Simpan gambar RGB dengan transparansi sebagai GeoTIFF dengan informasi geospasial.
    Menulis empat band (RGB + Alpha) dan mempertahankan transparansi serta menghilangkan garis hitam di pinggir.

    :param image: Gambar dengan transparansi (RGBA, NumPy array)
    :param metadata: Metadata dari file GeoTIFF asli
    :param save_geotif_path: Path untuk menyimpan file GeoTIFF
    """
    crs = "EPSG:4326"  # Sistem koordinat yang digunakan
    res_x_m, res_y_m = metadata.get("Resolution_Meter", (1, 1))
    top_left_x, top_left_y = metadata["Bounding Box (EPSG:4326)"]["Top Left"]

    # Konversi resolusi meter ke derajat
    deg_per_meter = 1 / 111320  # Perkiraan di ekuator (1 derajat ~ 111.32 km)
    res_x_deg = res_x_m * deg_per_meter
    res_y_deg = res_y_m * deg_per_meter

    transform = from_origin(top_left_x, top_left_y, res_x_deg, res_y_deg)

    # Pastikan nilai piksel berada dalam rentang 0-255 untuk RGB dan alpha
    image = np.clip(image, 0, 255).astype(np.uint8)

    # Pastikan gambar memiliki 4 channel (RGBA)
    if image.shape[2] == 3:  # Jika hanya RGB, tambahkan alpha channel
        alpha_channel = np.full((image.shape[0], image.shape[1]), 255, dtype=np.uint8)  # Alpha 255 untuk non-transparan
        image = np.dstack((image, alpha_channel))  # Menambahkan alpha channel

    # Mengatur transparansi
    black_threshold = 10  # Threshold untuk mendeteksi latar belakang hitam
    mask = np.all(image[:, :, :3] < black_threshold, axis=2)  # Mask untuk deteksi area hitam
    image[mask, 3] = 0  # Set alpha channel ke 0 untuk area hitam (transparan)
    image[~mask, 3] = 255  # Set alpha channel ke 255 untuk area lainnya (tidak transparan)

    # Menghilangkan garis hitam di pinggir gambar dengan operasi morfologi (erosion)
    alpha_channel = image[:, :, 3]  # Ambil alpha channel
    kernel = np.ones((5, 5), np.uint8)  # Ukuran kernel untuk operasi morfologi
    alpha_channel = cv2.erode(alpha_channel, kernel, iterations=1)  # Erosi untuk menghilangkan garis hitam

    # Menggabungkan kembali alpha channel yang sudah diperbaiki
    image[:, :, 3] = alpha_channel

    # Menyimpan gambar ke dalam GeoTIFF dengan 4 band (RGBA)
    with rasterio.open(
        save_geotif_path,
        "w",
        driver="GTiff",
        height=image.shape[0],
        width=image.shape[1],
        count=4,  # 4 band untuk RGBA
        dtype='uint8',  # Gunakan uint8 untuk 8-bit alpha channel
        crs=crs,  # EPSG:4326 untuk koordinat LongLat
        transform=transform,
        compress='LZW'  # Gunakan kompresi lossless
    ) as dst:
        dst.write(image[:, :, 2], 1)  # Blue band
        dst.write(image[:, :, 1], 2)  # Green band
        dst.write(image[:, :, 0], 3)  # Red band
        dst.write(image[:, :, 3], 4)  # Alpha band

    print(f"Gambar disimpan sebagai GeoTIFF dengan transparansi di: {save_geotif_path}")
