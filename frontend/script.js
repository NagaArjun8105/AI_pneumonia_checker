/**
 * script.js - Frontend logic for Explainable Medical AI Framework
 * Handles: Image preview, API analysis, Demo data population, and UI state management.
 */

document.addEventListener('DOMContentLoaded', () => {
    // --- Elements ---
    const imageInput = document.getElementById('image');
    const previewContainer = document.getElementById('preview-container');
    const previewImage = document.getElementById('preview');
    const analyzeBtn = document.getElementById('analyze');
    const demoBtn = document.getElementById('demo');
    const symptomsInput = document.getElementById('symptoms');
    const statusMsg = document.getElementById('status-message');

    // Output Elements
    const elImageCondition = document.getElementById('image_condition');
    const elImageConfidence = document.getElementById('image_confidence');
    const elImageExplanation = document.getElementById('image_explanation');
    
    const elExtracted = document.getElementById('extracted');
    const elNlpExplanation = document.getElementById('nlp_explanation');
    
    const elFinalCondition = document.getElementById('condition');
    const elFinalConfidence = document.getElementById('confidence');
    const elFinalExplanation = document.getElementById('explanation');
    
    const elSafety = document.getElementById('safety');
    const elGradcam = document.getElementById('gradcam');
    const elGradcamPlaceholder = document.getElementById('gradcam-placeholder');

    // --- State & Helpers ---
    
    /**
     * Resets the output section to initial state
     */
    function resetOutput() {
        const placeholders = ['—', 'Pending...', 'N/A'];
        [elImageCondition, elImageConfidence, elImageExplanation, elExtracted, elNlpExplanation, elFinalCondition, elFinalConfidence, elFinalExplanation].forEach(el => {
            el.textContent = '—';
        });
        
        elSafety.classList.add('hidden');
        elGradcamPlaceholder.classList.remove('hidden');
        // Keep existing gradcam image if available or reset to base if preferred
        // elGradcam.classList.add('hidden');
        
        statusMsg.className = 'status-message hidden';
        statusMsg.textContent = '';
    }

    /**
     * Displays status/error messages in the UI
     */
    function showStatus(message, type = 'loading') {
        statusMsg.textContent = message;
        statusMsg.className = `status-message status-${type}`;
    }

    // --- Event Listeners ---

    // Handle Image Preview
    imageInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (event) => {
                previewImage.src = event.target.result;
                previewContainer.classList.remove('hidden');
            };
            reader.readAsDataURL(file);
        } else {
            previewContainer.classList.add('hidden');
            previewImage.src = '';
        }
    });

    // Handle Analyze Button
    analyzeBtn.addEventListener('click', async () => {
        const symptoms = symptomsInput.value.trim();
        const imageFile = imageInput.files[0];

        if (!symptoms && !imageFile) {
            showStatus('Required: Please provide symptoms text or upload an X-ray image.', 'error');
            return;
        }

        // Prepare request
        const formData = new FormData();
        formData.append('symptoms', symptoms);
        if (imageFile) {
            formData.append('image', imageFile);
        }

        // UI State: Loading
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = 'Analyzing...';
        showStatus('Running multimodal inference models...', 'loading');
        resetOutput();

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({}));
                throw new Error(errorData.detail || 'The inference server returned an error. Please check backend connectivity.');
            }

            const data = await response.json();
            updateUI(data);
            showStatus('Analysis complete.', 'loading');
            setTimeout(() => statusMsg.classList.add('hidden'), 3000);

        } catch (error) {
            console.error('Analysis error:', error);
            showStatus(`Error: ${error.message}`, 'error');
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Analyze';
        }
    });

    /**
     * Updates the UI with API response data
     */
    function updateUI(data) {
        // 1. Image Prediction
        if (data.image_prediction) {
            elImageCondition.textContent = data.image_prediction.condition || 'No finding';
            elImageConfidence.textContent = formatConfidence(data.image_prediction.confidence);
            elImageExplanation.textContent = data.image_prediction.explanation || 'Visual features evaluated.';
        }

        // 2. Extracted Symptoms
        if (data.symptom_analysis) {
            const symptoms = data.symptom_analysis.extracted_symptoms || [];
            elExtracted.textContent = symptoms.length > 0 ? symptoms.join(', ') : 'No specific symptoms identified';
            elNlpExplanation.textContent = data.symptom_analysis.explanation || 'Textual analysis performed.';
        }

        // 3. Final Fused Decision
        if (data.fused_decision) {
            // Note: Data is expected to be a standard object
            elFinalCondition.textContent = data.fused_decision.condition || 'Indeterminate';
            elFinalConfidence.textContent = formatConfidence(data.fused_decision.confidence);
            elFinalExplanation.textContent = data.fused_decision.explanation || 'Integrated analysis of symptoms and imaging.';
        }

        // 4. Safety Warning
        if (data.safety_warning) {
            elSafety.querySelector('.safety-text').textContent = data.safety_warning;
            elSafety.classList.remove('hidden');
        }

        // 5. Grad-CAM Image
        if (data.gradcam_image || data.gradcam_path) {
            elGradcamPlaceholder.classList.add('hidden');
            // Prefer base64 image if present, otherwise use path
            if (data.gradcam_image) {
                elGradcam.src = data.gradcam_image;
            } else {
                // Add cache buster to refresh the static image
                elGradcam.src = `${data.gradcam_path}?t=${new Date().getTime()}`;
            }
        }
    }

    /**
     * Helper to format confidence levels
     */
    function formatConfidence(val) {
        if (val === undefined || val === null) return 'N/A';
        // Handle both 0.85 and 85 if they appear
        const num = parseFloat(val);
        if (isNaN(num)) return val;
        if (num <= 1) return (num * 100).toFixed(2) + '%';
        return num.toFixed(2) + '%';
    }

    // Handle Demo Button
    demoBtn.addEventListener('click', () => {
        // Realistic demo case: Pneumonia
        symptomsInput.value = "Patient presents with persistent cough, high fever (102°F), and chest tightness for the past 3 days. Occasional shortness of breath during exertion.";
        
        // Mock data structure matching backend API
        const demoData = {
            image_prediction: {
                condition: "PNEUMONIA",
                confidence: 0.912,
                explanation: "The model detected localized opacities in the lower right lobe, suggesting consolidations consistent with bacterial pneumonia."
            },
            symptom_analysis: {
                extracted_symptoms: ["cough", "high fever", "chest tightness", "shortness of breath"],
                explanation: "NLP extracted multiple high-risk respiratory symptoms. Fever and dyspnea strongly correlate with pulmonary infection."
            },
            fused_decision: {
                condition: "PNEUMONIA",
                confidence: 0.945,
                explanation: "High confidence fusion: The presence of classic radiographic opacities combined with clinical symptoms (fever, cough) confirms the diagnosis focus."
            },
            safety_warning: "Academic Demo: This prediction is based on synthetic rules. Not for clinical diagnostic use.",
            gradcam_path: "/gradcam.png" // Fallback to provided file
        };

        showStatus('Simulating multimodal analysis...', 'loading');
        setTimeout(() => {
            updateUI(demoData);
            showStatus('Demo analysis complete.', 'loading');
            setTimeout(() => statusMsg.classList.add('hidden'), 2000);
        }, 800);
    });

});
