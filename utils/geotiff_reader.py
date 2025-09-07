import rasterio
from pyproj import Transformer

def read_geotiff_metadata(source):
    """Membaca metadata dari file GeoTIFF, menampilkan koordinat dalam EPSG:4326 & UTM, serta menghitung resolusi piksel dalam meter dan mengonversi seluruh koordinat piksel ke longitude dan latitude."""
    
    with rasterio.open(source) as src:
        # Baca sistem koordinat asli (CRS)
        crs_source = src.crs
        print("Sistem Koordinat Asli (CRS):", crs_source)

        # Baca transformasi geospasial
        transform = src.transform
        width, height = src.width, src.height
        res_x, res_y = src.res  # Resolusi piksel dalam derajat (longitude, latitude)

        # Koordinat sudut dalam EPSG:4326 (tanpa konversi)
        lon_min, lat_max = transform * (0, 0)  # Kiri atas
        lon_max, lat_min = transform * (width, height)  # Kanan bawah

        print("\n📍 Koordinat dalam EPSG:4326 (Longitude, Latitude):")
        print(f"Kiri Atas:  ({lon_min}, {lat_max})")
        print(f"Kanan Bawah: ({lon_max}, {lat_min})")
        print(f"📏 Resolusi Piksel: ({res_x} x {res_y}) derajat/piksel")

        # Tentukan zona UTM berdasarkan longitude
        utm_zone = int((lon_min + 180) / 6) + 1         # UTM membagi permukaan bumi menjadi 60 zona vertikal
        hemisphere = 'S' if lat_max < 0 else 'N'        # Menentukan belahan bumi (Selatan/N)
        epsg_code = f"EPSG:327{utm_zone}" if lat_max < 0 else f"EPSG:326{utm_zone}"  # 327xx untuk Selatan, 326xx untuk Utara

        print(f"\n🌍 Sistem Koordinat UTM: {epsg_code} (Zona {utm_zone}{hemisphere})")

        # Konversi koordinat sudut kiri atas dan satu piksel ke UTM
        transformer = Transformer.from_crs(crs_source, epsg_code, always_xy=True)
        x_utm, y_utm = transformer.transform(lon_min, lat_max)
        x_max, y_min = transformer.transform(lon_min + res_x, lat_max + res_y)  # Transformasi 1 piksel ke UTM

        # Hitung resolusi piksel dalam meter
        res_x_m = abs(x_max - x_utm)
        res_y_m = abs(y_min - y_utm)

        print(f"📏 Resolusi Piksel: {res_x_m:.2f} x {res_y_m:.2f} meter/piksel\n")

        # Mengonversi seluruh koordinat piksel menjadi koordinat longitude dan latitude
        longlat_coordinates = []
        for row in range(height):
            for col in range(width):
                # Koordinat piksel
                lon, lat = transform * (col, row)
                longlat_coordinates.append((lon, lat))

        # Menampilkan beberapa koordinat longitude dan latitude pertama sebagai contoh
        print(f"\nBeberapa koordinat Longitude dan Latitude pertama:")
        for i in range(min(5, len(longlat_coordinates))):  # Menampilkan hingga 5 koordinat pertama
            print(f"Koordinat {i+1}: {longlat_coordinates[i]}")

        return {
            "CRS": str(crs_source),
            "Bounding Box (EPSG:4326)": {
                "Top Left": (lon_min, lat_max),
                "Bottom Right": (lon_max, lat_min),
            },
            "UTM_Zone": f"{utm_zone}{hemisphere}",
            "EPSG_UTM": epsg_code,
            "UTM_Coordinates": (x_utm, y_utm),
            "Resolution_Meter": (res_x_m, res_y_m),
            "LongLat_Coordinates": longlat_coordinates  # Mengembalikan koordinat Longitude dan Latitude
        }

def get_resolution(tif_path):
    """Mengambil resolusi geospasial dari file GeoTIFF."""
    with rasterio.open(tif_path) as src:
        res_x, res_y = src.res  # Resolusi dalam satuan koordinat asli (misal meter atau derajat)
    return res_x, res_y
