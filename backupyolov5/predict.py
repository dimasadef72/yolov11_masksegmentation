# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Run YOLOv5 segmentation inference on images, videos, directories, streams, etc.

Usage - sources:
    $ python segment/predict.py --weights yolov5s-seg.pt --source 0                               # webcam
                                                                  img.jpg                         # image
                                                                  vid.mp4                         # video
                                                                  screen                          # screenshot
                                                                  path/                           # directory
                                                                  list.txt                        # list of images
                                                                  list.streams                    # list of streams
                                                                  'path/*.jpg'                    # glob
                                                                  'https://youtu.be/LNwODJXcvt4'  # YouTube
                                                                  'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP stream

Usage - formats:
    $ python segment/predict.py --weights yolov5s-seg.pt                 # PyTorch
                                          yolov5s-seg.torchscript        # TorchScript
                                          yolov5s-seg.onnx               # ONNX Runtime or OpenCV DNN with --dnn
                                          yolov5s-seg_openvino_model     # OpenVINO
                                          yolov5s-seg.engine             # TensorRT
                                          yolov5s-seg.mlmodel            # CoreML (macOS-only)
                                          yolov5s-seg_saved_model        # TensorFlow SavedModel
                                          yolov5s-seg.pb                 # TensorFlow GraphDef
                                          yolov5s-seg.tflite             # TensorFlow Lite
                                          yolov5s-seg_edgetpu.tflite     # TensorFlow Edge TPU
                                          yolov5s-seg_paddle_model       # PaddlePaddle
"""

import argparse
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import time

# geotif read file
from geotiff_reader import read_geotiff_metadata

import rasterio
from rasterio.transform import from_origin

# save geotiff file
from save_geotiff import save_as_geotiff

#geoJSON
import geojson

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from ultralytics.utils.plotting import Annotator, colors, save_one_box

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (
    LOGGER,
    Profile,
    check_file,
    check_img_size,
    check_imshow,
    check_requirements,
    colorstr,
    cv2,
    increment_path,
    non_max_suppression,
    print_args,
    scale_boxes,
    scale_segments,
    strip_optimizer,
)
from utils.segment.general import masks2segments, process_mask, process_mask_native
from utils.torch_utils import select_device, smart_inference_mode

@smart_inference_mode()
def run(
    weights=ROOT / "yolov5s-seg.pt",  # model.pt path(s)
    source=ROOT / "data/images",  # file/dir/URL/glob/screen/0(webcam)
    data=ROOT / "data/coco128.yaml",  # dataset.yaml path
    imgsz=(2016,1504),  # inference size (height, width)
    conf_thres=0.25,  # confidence threshold
    iou_thres=0.45,  # NMS IOU threshold
    max_det=1000,  # maximum detections per image
    device="",  # cuda device, i.e. 0 or 0,1,2,3 or cpu
    view_img=False,  # show results
    save_txt=False,  # save results to *.txt
    save_conf=False,  # save confidences in --save-txt labels
    save_crop=False,  # save cropped prediction boxes
    nosave=False,  # do not save images/videos
    classes=None,  # filter by class: --class 0, or --class 0 2 3
    agnostic_nms=False,  # class-agnostic NMS
    augment=False,  # augmented inference
    visualize=False,  # visualize features
    update=False,  # update all models
    project=ROOT / "runs/predict-seg",  # save results to project/name
    name="exp",  # save results to project/name
    exist_ok=False,  # existing project/name ok, do not increment
    line_thickness=3,  # bounding box thickness (pixels)
    hide_labels=False,  # hide labels
    hide_conf=False,  # hide confidences
    half=False,  # use FP16 half-precision inference
    dnn=False,  # use OpenCV DNN for ONNX inference
    vid_stride=1,  # video frame-rate stride
    retina_masks=False,
):
        """Run YOLOv5 segmentation inference on diverse sources including images, videos, directories, and streams."""
        source = str(source)
        save_img = not nosave and not source.endswith(".txt")  # save inference images
        is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
        is_url = source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
        webcam = source.isnumeric() or source.endswith(".streams") or (is_url and not is_file)
        screenshot = source.lower().startswith("screen")
        if is_url and is_file:
            source = check_file(source)  # download

        # Directories
        save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)  # increment run
        (save_dir / "labels" if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir

        # Load model
        device = select_device(device)
        model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data, fp16=half)
        stride, names, pt = model.stride, model.names, model.pt
        imgsz = check_img_size(imgsz, s=stride)  # check image size

        # Dataloader
        bs = 1  # batch_size
        if webcam:
            view_img = check_imshow(warn=True)
            dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
            bs = len(dataset)
        elif screenshot:
            dataset = LoadScreenshots(source, img_size=imgsz, stride=stride, auto=pt)
        else:
            dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
        vid_path, vid_writer = [None] * bs, [None] * bs        

        # Baca metadata GeoTIFF
        metadata = read_geotiff_metadata(source)
        #print(f"Metadata GeoTIFF: {metadata}")  # Debugging: lihat isi metadata

        res_x_m, res_y_m = metadata.get("Resolution_Meter", (None, None))

        geotiff_data = read_geotiff_metadata(source)
        longlat_coordinates = geotiff_data['LongLat_Coordinates']   

        # Tampilkan hasil
        #print("\n📌 Hasil Pembacaan GeoTIFF:")
        #for key, value in metadata.items():
         #   print(f"{key}: {value}")

        # Run inference
        model.warmup(imgsz=(1 if pt else bs, 3, *imgsz))  # warmup
        seen, windows, dt = 0, [], (Profile(device=device), Profile(device=device), Profile(device=device))
        for path, im, im0s, vid_cap, s in dataset:
            start_time = time.time()

            # ✅ Deklarasikan `im0` lebih awal
            if isinstance(im0s, list):  # Untuk webcam mode
                im0 = im0s[0].copy()
            else:  # Untuk image atau video mode
                im0 = im0s.copy()
            
            # ✅ Hitung jumlah piksel gambar input
            height, width, _ = im0.shape  
            total_pixels = height * width  

            print(f"Ukuran Gambar: {width} x {height} piksel")
            print(f"Total Piksel: {total_pixels} piksel")

            with dt[0]:
                im = torch.from_numpy(im).to(model.device)
                im = im.half() if model.fp16 else im.float()  # uint8 to fp16/32
                im /= 255  # 0 - 255 to 0.0 - 1.0
                if len(im.shape) == 3:
                    im = im[None]  # expand for batch dim

                print(f"Ukuran Gambar Sebelum Resize: {im0.shape[1]} x {im0.shape[0]} piksel")
                print(f"Ukuran Tensor Sebelum Masuk Model: {im.shape}")  # Torch Tensor
                print(f"Ukuran Gambar Setelah Resize: {im.shape[3]} x {im.shape[2]} piksel")


            # Inference
            with dt[1]:
                visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
                pred, proto = model(im, augment=augment, visualize=visualize)[:2]

            # NMS
            with dt[2]:
                pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det, nm=32)

            # Second-stage classifier (optional)
            # pred = utils.general.apply_classifier(pred, classifier_model, im, im0s)

            # Inisialisasi prev_time sebelum memulai loop prediksi
            prev_time = time.time()
            # Process predictions
            for i, det in enumerate(pred):  # per image
                seen += 1
                if webcam:  # batch_size >= 1
                    p, im0, frame = path[i], im0s[i].copy(), dataset.count
                    s += f"{i}: "
                else:
                    p, im0, frame = path, im0s.copy(), getattr(dataset, "frame", 0)

                p = Path(p)  # to Path
                save_path = str(save_dir / p.name)  # im.jpg
                txt_path = str(save_dir / "labels" / p.stem) + ("" if dataset.mode == "image" else f"_{frame}")  # im.txt
                s += "{:g}x{:g} ".format(*im.shape[2:])  # print string
                imc = im0.copy() if save_crop else im0  # for save_crop
                annotator = Annotator(im0, line_width=line_thickness, example=str(names))
                if len(det):
                    if retina_masks:
                        # scale bbox first the crop masks
                        det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()  # rescale boxes to im0 size
                        masks = process_mask_native(proto[i], det[:, 6:], det[:, :4], im0.shape[:2])  # HWC
                    else:
                        masks = process_mask(proto[i], det[:, 6:], det[:, :4], im.shape[2:], upsample=True)  # HWC
                        det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()  # rescale boxes to im0 size
                    print(f"Bounding Box dalam ukuran asli (xmin, ymin, xmax, ymax):\n{det[:, :4]}")

                    # Segments
                    if save_txt:
                        segments = [
                            scale_segments(im0.shape if retina_masks else im.shape[2:], x, im0.shape, normalize=True)
                            for x in reversed(masks2segments(masks))
                        ]

                    # Print results
                    for c in det[:, 5].unique():
                        n = (det[:, 5] == c).sum()  # detections per class
                        s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                    # Mask plotting
                    annotator.masks(
                        masks,
                        colors=[colors(x, True) for x in det[:, 5]],
                        im_gpu=torch.as_tensor(im0, dtype=torch.float16).to(device).permute(2, 0, 1).flip(0).contiguous()
                        / 255
                        if retina_masks
                        else im[i],
                    )

                    sawah_count = 0  # Untuk menomori sawah dalam satu frame

                    # ✅ Pastikan ada mask sebelum melakukan iterasi
                    if masks is not None and masks.numel() > 0:
                        sawah_count = 0  # Untuk menomori sawah dalam satu frame

                        # Membuat list untuk menyimpan data geoJSON
                        geojson_data = {
                            "type": "FeatureCollection",
                            "features": []
                        }

                        for j, mask in enumerate(masks):
                            label = int(det[j, 5])  # Mengambil label objek dari deteksi YOLO

                            if label == 0:  # Jika objek terdeteksi sebagai sawah (label 0)
                                sawah_count += 1

                                # ✅ Konversi mask ke NumPy sebelum diproses
                                mask_binary = mask.squeeze().cpu().numpy() > 0

                                # ✅ Ambil bounding box sawah dari deteksi YOLO
                                x_min, y_min, x_max, y_max = det[j, :4]

                                # ✅ Pastikan bounding box berada dalam ukuran gambar asli
                                x_min, y_min, x_max, y_max = map(int, [x_min, y_min, x_max, y_max])
                                x_min = max(0, x_min)
                                y_min = max(0, y_min)
                                x_max = min(im0.shape[1] - 1, x_max)
                                y_max = min(im0.shape[0] - 1, y_max)

                                # ✅ Hitung koordinat tengah bounding box sawah
                                center_x = (x_min + x_max) // 2  
                                center_y = (y_min + y_max) // 2  

                                # ✅ Hitung jumlah pixel dalam area segmentasi sawah
                                area_pixels = np.sum(mask_binary.astype(np.uint8))

                                # ✅ Ambil ukuran gambar sebelum dan setelah resize langsung dari variabel
                                width_before = im0.shape[1]  # Lebar sebelum resize
                                height_before = im0.shape[0]  # Tinggi sebelum resize

                                width_after = im.shape[3]  # Lebar setelah resize (dari tensor)
                                height_after = im.shape[2]  # Tinggi setelah resize (dari tensor)

                                # Debugging: Menampilkan nilai lebar dan tinggi sebelum dan setelah resize
                                print(f"Lebar gambar sebelum resize: {width_before}, Tinggi gambar sebelum resize: {height_before}")
                                print(f"Lebar gambar setelah resize: {width_after}, Tinggi gambar setelah resize: {height_after}")

                                # ✅ Hitung rasio skala otomatis
                                scale_x = width_before / width_after
                                scale_y = height_before / height_after

                                print(f"Scale_x: {scale_x}, Scale_y: {scale_y}")

                                # buat polygon

                                # ✅ Temukan kontur pada mask biner
                                contours, _ = cv2.findContours(mask_binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                                # Jika lebih dari satu kontur ditemukan, pilih kontur dengan luas terbesar
                                if len(contours) > 1:
                                    contours = sorted(contours, key=cv2.contourArea, reverse=True)  # Sortir berdasarkan area
                                    largest_contour = contours[0]  # Pilih kontur terbesar
                                else:
                                    largest_contour = contours[0]  # Jika hanya ada 1 kontur, ambil kontur itu

                                # Mengonversi koordinat kontur (pixel) menjadi koordinat UTM
                                longlat_contour = []  

                                # Loop untuk setiap titik dalam kontur (hanya kontur terbesar)
                                for point in largest_contour.squeeze():  # Mengakses setiap titik dalam kontur
                                    x_pixel, y_pixel = point[0], point[1]

                                    # ✅ Menghitung koordinat asli berdasarkan faktor skala
                                    x_original = x_pixel * scale_x
                                    y_original = y_pixel * scale_y

                                    #print(f"Indeks yang dihitung: {int(y_original) * width + int(x_original)}")
                                    #print(f"Panjang longlat_coordinates: {len(longlat_coordinates)}")

                                    # ✅ Mengonversi koordinat asli ke longlat
                                    x_longlat, y_longlat = longlat_coordinates[int(y_original) * width + int(x_original)]  # Gunakan indeks sesuai koordinat

                                    # Menyimpan hasil konversi koordinat UTM
                                    longlat_contour.append((x_longlat, y_longlat))

                                    # Menampilkan koordinat tiap titik polygon
                                    #print(f"Koordinat titik {len(longlat_contour)}: Longitude = {x_longlat}, Latitude = {y_longlat}")

                                # hitung luas

                                # ✅ Konversi jumlah piksel segmentasi ke ukuran gambar asli
                                area_pixels_original = area_pixels * (scale_x * scale_y)

                                # ✅ Konversi ke meter² menggunakan resolusi
                                luas_sawah_m2 = (area_pixels_original * (res_x_m ** 2)) 
                                luas_sawah_ha = luas_sawah_m2 / 10_000  # Konversi ke hektar

                                # ✅ Tambahkan titik di tengah sawah agar lebih jelas
                                cv2.circle(im0, (center_x, center_y), 3, (0, 0, 255), -1)  # Titik kecil merah

                                # ✅ Tampilkan teks dengan bounding box kecil
                                text = f"{luas_sawah_m2} m^2"
                                font_scale = 0.5  # Ukuran font lebih kecil agar lebih rapi
                                thickness = 1

                                # 🔹 Hitung ukuran teks
                                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
                                text_x = center_x - text_size[0] // 2
                                text_y = center_y - 10  

                                # 🔹 Buat kotak kecil di sekitar teks (padding kecil)
                                cv2.rectangle(im0, (text_x - 3, text_y - text_size[1] - 3), 
                                            (text_x + text_size[0] + 3, text_y + 3), 
                                            (255, 255, 255), -1)  # Kotak kecil putih

                                # ✅ Tambahkan teks luas sawah dengan warna hitam agar terbaca
                                cv2.putText(im0, text, (text_x, text_y),  
                                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)

                                print(f"Sawah {sawah_count}: {area_pixels_original:.2f} pixels → {luas_sawah_m2:.2f} m² ({luas_sawah_ha:.4f} ha)\n") 

                                #simpan geoJSON
                                # Membuat feature geoJSON untuk polygon
                                feature = {
                                    "type": "Feature",
                                    "geometry": {
                                        "type": "Polygon",
                                        "coordinates": [longlat_contour]  # Menyimpan koordinat kontur sebagai polygon
                                    },
                                    "properties": {
                                        "sawah_id": sawah_count,
                                        "luas_sawah_m2": area_pixels_original * (scale_x * scale_y) * (res_x_m ** 2),  # Luas sawah dalam meter persegi
                                        "luas_sawah_ha": (area_pixels_original * (scale_x * scale_y) * (res_x_m ** 2)) / 10000  # Luas sawah dalam hektar
                                    }
                                }

                                # Menambahkan feature ke dalam geoJSON
                                geojson_data["features"].append(feature)                   

                    # Write results
                    for j, (*xyxy, conf, cls) in enumerate(reversed(det[:, :6])):
                        if save_txt:  # Write to file
                            seg = segments[j].reshape(-1)  # (n,2) to (n*2)
                            line = (cls, *seg, conf) if save_conf else (cls, *seg)  # label format
                            with open(f"{txt_path}.txt", "a") as f:
                                f.write(("%g " * len(line)).rstrip() % line + "\n")

                        if save_img or save_crop or view_img:  # Add bbox to image
                            c = int(cls)  # integer class
                            label = None if hide_labels else (names[c] if hide_conf else f"{names[c]} {conf:.2f}")
                            annotator.box_label(xyxy, label, color=colors(c, True))
                            # annotator.draw.polygon(segments[j], outline=colors(c, True), width=3)
                        if save_crop:
                            save_one_box(xyxy, imc, file=save_dir / "crops" / names[c] / f"{p.stem}.jpg", BGR=True)

                # Tentukan path GeoJSON berdasarkan save_path (misalnya, mengganti ekstensi menjadi .geojson)
                geojson_output_path = save_path.replace(".tif", "_sawah.geojson").replace(".mp4", "_sawah.geojson")

                # Menyimpan GeoJSON ke file dengan path yang sesuai
                with open(geojson_output_path, 'w') as f:
                    geojson.dump(geojson_data, f)

                print(f"GeoJSON file '{geojson_output_path}' telah disimpan.")
                
                # Stream results
                im0 = annotator.result()
        
                # Display FPS setelah semua proses selesai
                end_time = time.time()
                fps = 1 / (end_time - start_time)
                cv2.putText(im0, f'FPS: {fps:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                if view_img:
                    if platform.system() == "Linux" and p not in windows:
                        windows.append(p)
                        cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize (Linux)
                        cv2.resizeWindow(str(p), im0.shape[1], im0.shape[0])
                    cv2.imshow(str(p), im0)
                    if cv2.waitKey(1) == ord("q"):  # 1 millisecond
                        exit()

                # Save results (image with detections)
                if save_img:
                    if dataset.mode == "image":
                        cv2.imwrite(save_path, im0)

                        # Tentukan path GeoTIFF yang berbeda untuk gambar dengan informasi geospasial
                        save_geotif_path = save_path.replace(".tif", "_geospatial.tif")  # Menambahkan suffix "_geospatial" untuk GeoTIFF

                        # Simpan juga sebagai GeoTIFF
                        save_as_geotiff(im0, metadata, save_geotif_path)
                    else:  # 'video' or 'stream'
                        if vid_path[i] != save_path:  # new video
                            vid_path[i] = save_path
                            if isinstance(vid_writer[i], cv2.VideoWriter):
                                vid_writer[i].release()  # release previous video writer
                            if vid_cap:  # video
                                fps = vid_cap.get(cv2.CAP_PROP_FPS)
                                w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                            else:  # stream
                                fps, w, h = 30, im0.shape[1], im0.shape[0]
                            save_path = str(Path(save_path).with_suffix(".mp4"))  # force *.mp4 suffix on results videos
                            vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                        vid_writer[i].write(im0)

            # Print time (inference-only)
            LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{dt[1].dt * 1e3:.1f}ms")

        # Print results
        t = tuple(x.t / seen * 1e3 for x in dt)  # speeds per image
        LOGGER.info(f"Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {(1, 3, *imgsz)}" % t)
        if save_txt or save_img:
            s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ""
            LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")
        if update:
            strip_optimizer(weights[0])  # update model (to fix SourceChangeWarning)


def parse_opt():
    """Parses command-line options for YOLOv5 inference including model paths, data sources, inference settings, and
    output preferences.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", type=str, default=ROOT / "droneversion3_75epoch_seg.pt", help="model path(s)")
    parser.add_argument("--source", type=str, default=ROOT / "/home/adedi/Documents/Tugas_Akhir/Data/File Agisoft/atr.tif", help="file/dir/URL/glob/screen/0(webcam)")
    parser.add_argument("--data", type=str, default=ROOT / "data/databaru4sub.yaml", help="(optional) dataset.yaml path")
    parser.add_argument("--imgsz", "--img", "--img-size", nargs="+", type=int, default=[640], help="inference size h,w")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=1000, help="maximum detections per image")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--view-img", action="store_true", help="show results")
    parser.add_argument("--save-txt", action="store_true", help="save results to *.txt")
    parser.add_argument("--save-conf", action="store_true", help="save confidences in --save-txt labels")
    parser.add_argument("--save-crop", action="store_true", help="save cropped prediction boxes")
    parser.add_argument("--nosave", action="store_true", help="do not save images/videos")
    parser.add_argument("--classes", nargs="+", type=int, help="filter by class: --classes 0, or --classes 0 2 3")
    parser.add_argument("--agnostic-nms", action="store_true", help="class-agnostic NMS")
    parser.add_argument("--augment", action="store_true", help="augmented inference")
    parser.add_argument("--visualize", action="store_true", help="visualize features")
    parser.add_argument("--update", action="store_true", help="update all models")
    parser.add_argument("--project", default=ROOT / "runs/predict-seg", help="save results to project/name")
    parser.add_argument("--name", default="exp", help="save results to project/name")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--line-thickness", default=3, type=int, help="bounding box thickness (pixels)")
    parser.add_argument("--hide-labels", default=False, action="store_true", help="hide labels")
    parser.add_argument("--hide-conf", default=False, action="store_true", help="hide confidences")
    parser.add_argument("--half", action="store_true", help="use FP16 half-precision inference")
    parser.add_argument("--dnn", action="store_true", help="use OpenCV DNN for ONNX inference")
    parser.add_argument("--vid-stride", type=int, default=1, help="video frame-rate stride")
    parser.add_argument("--retina-masks", action="store_true", help="whether to plot masks in native resolution")
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
    print_args(vars(opt))
    return opt


def main(opt):
    """Executes YOLOv5 model inference with given options, checking for requirements before launching."""
    check_requirements(ROOT / "requirements.txt", exclude=("tensorboard", "thop"))
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
