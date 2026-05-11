const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const dropZoneContent = document.querySelector('.drop-zone-content');
const predictBtn = document.getElementById('predictBtn');
const resultsCard = document.getElementById('resultsCard');
const predictionLabel = document.getElementById('predictionLabel');
const confidenceLabel = document.getElementById('confidenceLabel');
const confidenceBars = document.getElementById('confidenceBars');
const loader = document.getElementById('loader');

let selectedFile = null;

// Drag and Drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
});

dropZone.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file.');
        return;
    }
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        preview.src = e.target.result;
        preview.classList.remove('hidden');
        dropZoneContent.classList.add('hidden');
        predictBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

// Prediction
predictBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    const formData = new FormData();
    formData.append('file', selectedFile);

    loader.classList.remove('hidden');
    resultsCard.classList.add('hidden');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error('Prediction failed');

        const data = await response.json();
        displayResults(data);
    } catch (error) {
        console.error(error);
        alert('An error occurred during prediction.');
    } finally {
        loader.classList.add('hidden');
    }
});

function displayResults(data) {
    predictionLabel.textContent = data.prediction;
    confidenceLabel.textContent = `${(data.confidence * 100).toFixed(1)}% Confidence`;
    
    confidenceBars.innerHTML = '';
    data.all_predictions.forEach(pred => {
        const percentage = (pred.probability * 100).toFixed(1);
        const row = document.createElement('div');
        row.className = 'bar-row';
        row.innerHTML = `
            <div class="bar-labels">
                <span style="text-transform: capitalize;">${pred.class}</span>
                <span>${percentage}%</span>
            </div>
            <div class="bar-bg">
                <div class="bar-fill" style="width: 0%"></div>
            </div>
        `;
        confidenceBars.appendChild(row);
        
        // Trigger animation
        setTimeout(() => {
            row.querySelector('.bar-fill').style.width = `${percentage}%`;
        }, 100);
    });

    resultsCard.classList.remove('hidden');
    resultsCard.scrollIntoView({ behavior: 'smooth' });
}
