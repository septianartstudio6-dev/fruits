// --- KONFIGURASI MODEL ---
const MODEL_PATH = 'best_quantized_int8.onnx';
const INPUT_SIZE = 640;
const CONF_THRESHOLD = 0.25; // Ambang batas kepercayaan deteksi (sesuaikan)
const IOU_THRESHOLD = 0.45;  // Ambang batas Non-Maximum Suppression (NMS)

// Kelas Buah Anda (16 Kelas + 1 Background/Nol, disesuaikan dari analisis)
const CLASS_NAMES = [
    'Alpukat', 'Anggur', 'Apel', 'Apel Hijau', 'Jeruk', 'Lemon', 'Mangga', 
    'Melon', 'Nanas', 'Pepaya', 'Pir', 'Pisang', 'Rambutan', 'Salak', 
    'Semangka', 'Stroberi'
];
const NUM_CLASSES = CLASS_NAMES.length;

// --- ELEMEN DOM ---
const video = document.getElementById('videoElement');
const canvas = document.getElementById('detectionCanvas');
const ctx = canvas.getContext('2d');
const statusDiv = document.getElementById('status');

let session = null;
let modelLoaded = false;
let frameWidth = 0;
let frameHeight = 0;

// --- UTILITY: NMS (Non-Maximum Suppression) ---
// Perhatian: Ini adalah NMS SANGAT SEDERHANA. Untuk produksi,
// gunakan library NMS yang sudah teruji atau implementasi yang lebih canggih.
function iou(box1, box2) {
    // [x, y, w, h] format
    const area1 = box1[2] * box1[3];
    const area2 = box2[2] * box2[3];
    
    const x1 = Math.max(box1[0], box2[0]);
    const y1 = Math.max(box1[1], box2[1]);
    const x2 = Math.min(box1[0] + box1[2], box2[0] + box2[2]);
    const y2 = Math.min(box1[1] + box1[3], box2[1] + box2[3]);
    
    const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const union = area1 + area2 - intersection;
    return intersection / union;
}

function nonMaxSuppression(boxes, scores, iouThreshold) {
    const indices = scores.map((score, index) => index).sort((a, b) => scores[b] - scores[a]);
    const selected = [];
    
    while (indices.length > 0) {
        const i = indices.shift();
        selected.push(i);
        
        for (let j = 0; j < indices.length; j++) {
            const k = indices[j];
            if (iou(boxes[i], boxes[k]) > iouThreshold) {
                indices.splice(j, 1);
                j--;
            }
        }
    }
    return selected;
}

// --- FUNGSI UTAMA ---

async function loadModel() {
    statusDiv.innerText = `Memuat model ONNX...`;
    try {
        // Menginisialisasi sesi ONNX Runtime
        session = await ort.InferenceSession.create(MODEL_PATH);
        modelLoaded = true;
        statusDiv.innerText = `✅ Model ${session.handler.name} siap! FPS: 0`;
        startCamera();
    } catch (e) {
        statusDiv.innerText = `❌ Gagal memuat model: ${e.message}`;
        console.error("Gagal memuat model:", e);
    }
}

function startCamera() {
    statusDiv.innerText = 'Mengaktifkan kamera...';
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })
            .then(stream => {
                video.srcObject = stream;
                video.onloadedmetadata = () => {
                    video.play();
                    frameWidth = video.videoWidth;
                    frameHeight = video.videoHeight;

                    // Atur ukuran canvas sesuai stream video
                    canvas.width = frameWidth;
                    canvas.height = frameHeight;
                    
                    statusDiv.innerText = 'Kamera aktif. Mulai deteksi...';
                    detectionLoop();
                };
            })
            .catch(err => {
                statusDiv.innerText = `❌ Gagal mengakses kamera: ${err.name}`;
                console.error("Gagal mengakses kamera:", err);
            });
    } else {
        statusDiv.innerText = 'Browser tidak mendukung mediaDevices.getUserMedia.';
    }
}

// --- PRE-PROCESSING ---
function preProcess(frame) {
    // Buat canvas sementara untuk resize
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = INPUT_SIZE;
    tempCanvas.height = INPUT_SIZE;
    const tempCtx = tempCanvas.getContext('2d');
    
    // Gambar frame video ke canvas sementara dan resize
    tempCtx.drawImage(frame, 0, 0, INPUT_SIZE, INPUT_SIZE);

    const imageData = tempCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    const floatData = new Float32Array(1 * 3 * INPUT_SIZE * INPUT_SIZE); // 1 batch x 3 channel x 640 x 640

    let offset = 0;
    for (let c = 0; c < 3; c++) { // CHW (Channel, Height, Width)
        for (let i = 0; i < INPUT_SIZE * INPUT_SIZE; i++) {
            // Data dalam imageData adalah RGBA. Kita hanya ambil RGB
            // Normalisasi: / 255.0
            floatData[offset + i] = imageData[i * 4 + c] / 255.0; 
        }
        offset += INPUT_SIZE * INPUT_SIZE;
    }

    // Buat ONNX Tensor
    return new ort.Tensor('images', floatData, [1, 3, INPUT_SIZE, INPUT_SIZE]);
}


// --- POST-PROCESSING ---
function postProcess(output, frameW, frameH) {
    // YOLOv8 ONNX output shape: [1, 21, 8400] atau [1, 8400, 21]
    // Kita asumsikan output berbentuk [1, N_Boxes, N_Features] -> [1, 8400, 21]
    // 21 = [x, y, w, h] + obj_score + 16 class_scores

    const outputData = output.values;
    const numBoxes = 8400; // Jumlah total box prediksi
    const numFeatures = 4 + NUM_CLASSES; // 4: [cx, cy, w, h] + 16: class_scores

    const boxes = [];
    const scores = [];
    const classIds = [];

    // Loop melalui semua box yang mungkin
    for (let i = 0; i < numBoxes; i++) {
        const boxIndex = i * numFeatures;
        
        // Objek skor tertinggi (dari 16 kelas)
        let maxScore = 0;
        let classId = -1;
        
        // Cari kelas dengan skor tertinggi (dimulai dari index 4)
        for (let c = 0; c < NUM_CLASSES; c++) {
            const score = outputData[boxIndex + 4 + c]; // Skor kelas C
            if (score > maxScore) {
                maxScore = score;
                classId = c;
            }
        }

        // Filter berdasarkan ambang batas kepercayaan
        if (maxScore > CONF_THRESHOLD) {
            // Ambil box [cx, cy, w, h]
            const cx = outputData[boxIndex + 0];
            const cy = outputData[boxIndex + 1];
            const w = outputData[boxIndex + 2];
            const h = outputData[boxIndex + 3];

            // Konversi dari [cx, cy, w, h] ke [x, y, w, h] (sudut kiri atas)
            const x = cx - w / 2;
            const y = cy - h / 2;
            
            // Konversi koordinat dari 640x640 ke dimensi frame asli
            const scaleX = frameW / INPUT_SIZE;
            const scaleY = frameH / INPUT_SIZE;

            boxes.push([
                x * scaleX, 
                y * scaleY, 
                w * scaleX, 
                h * scaleY
            ]);
            scores.push(maxScore);
            classIds.push(classId);
        }
    }

    // Terapkan NMS
    const selectedIndices = nonMaxSuppression(boxes, scores, IOU_THRESHOLD);
    
    const detections = [];
    for (const index of selectedIndices) {
        detections.push({
            box: boxes[index],
            score: scores[index],
            class: CLASS_NAMES[classIds[index]]
        });
    }

    return detections;
}

// --- LOOP INFERENSI ---
let lastTime = 0;
let fps = 0;

function detectionLoop(currentTime) {
    if (!modelLoaded || video.paused || video.ended) return;

    // Hitung FPS
    if (currentTime) {
        fps = 1000 / (currentTime - lastTime);
        lastTime = currentTime;
    }
    statusDiv.innerText = `✅ Model siap! FPS: ${fps.toFixed(1)}`;
    
    // 1. Pre-process frame
    const inputTensor = preProcess(video);

    // 2. Inferensi (Asynchronous)
    session.run({ [session.inputNames[0]]: inputTensor })
        .then(output => {
            // Ambil output tensor. Output YOLOv8 biasanya hanya satu.
            const outputTensor = output[session.outputNames[0]];

            // 3. Post-process (NMS, konversi koordinat)
            const detections = postProcess(outputTensor, frameWidth, frameHeight);
            
            // 4. Gambar hasil
            drawDetections(detections);

            // Ulangi loop
            requestAnimationFrame(detectionLoop);
        })
        .catch(error => {
            console.error("Kesalahan inferensi:", error);
            statusDiv.innerText = `❌ Kesalahan Inferensi.`;
            // Ulangi loop untuk mencoba lagi
            requestAnimationFrame(detectionLoop);
        });
}

// --- GAMBAR HASIL DETEKSI ---
function drawDetections(detections) {
    ctx.clearRect(0, 0, frameWidth, frameHeight);

    ctx.strokeStyle = '#FF0000';
    ctx.lineWidth = 3;
    ctx.font = '24px sans-serif';
    ctx.fillStyle = '#FF0000';
    
    for (const det of detections) {
        const [x, y, w, h] = det.box;
        const score = (det.score * 100).toFixed(1);
        const label = `${det.class} (${score}%)`;

        // Kotak Bounding Box
        ctx.strokeRect(x, y, w, h);

        // Label
        ctx.fillText(label, x + 5, y + 25);
    }
}

// Mulai aplikasi
loadModel();
