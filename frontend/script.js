(function () {
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const browseBtn = document.getElementById("browse-btn");
  const loadSampleBtn = document.getElementById("load-sample-btn");
  const uploadError = document.getElementById("upload-error");

  const previewSection = document.getElementById("preview-section");
  const previewImage = document.getElementById("preview-image");
  const previewFilename = document.getElementById("preview-filename");
  const analyseBtn = document.getElementById("analyse-btn");
  const changeImageBtn = document.getElementById("change-image-btn");
  const removeImageBtn = document.getElementById("remove-image-btn");

  const resultSection = document.getElementById("result-section");
  const resultBox = document.getElementById("result-box");
  const predictedClassEl = document.getElementById("predicted-class");
  const confidenceValueEl = document.getElementById("confidence-value");
  const confidenceBarEl = document.getElementById("confidence-bar");
  const analyseAnotherBtn = document.getElementById("analyse-another-btn");

  const gradcamSection = document.getElementById("gradcam-section");
  const gradcamOriginal = document.getElementById("gradcam-original");

  const feedbackSection = document.getElementById("feedback-section");
  const feedbackYesBtn = document.getElementById("feedback-yes-btn");
  const feedbackNoBtn = document.getElementById("feedback-no-btn");
  const correctionPanel = document.getElementById("correction-panel");
  const submitFeedbackBtn = document.getElementById("submit-feedback-btn");
  const feedbackConfirmation = document.getElementById("feedback-confirmation");

  let currentImageSrc =
    "https://lh3.googleusercontent.com/aida/ALJJyrB3uhubU7DV85gbG2HQoLWHdeEcK4t7CgFJt8K4qE81fRAYwQbUmXaUFQ9-hESxD9zI2mQfyHx-3-iHbcVhYVCCuObhp9epQ3TrWTUAwGJmkZq2KOhKsIj5uqmcmzcgAp4ISDySLffvv5boypJIb7AcSEIcOWpWwFJh-CMO5m59cf3EXVtBFzs9t7FSOVogMmgjiQCb8bXsRaXuObtj2L8ehwv3QXbMdY7xcvDeHrNc3mxhQQS4Qc2S";
  let sampleToggle = false;
  let currentPredictionId = null;

  function resetFeedback() {
    // Hide feedback-related panels
    correctionPanel.hidden = true;
    feedbackConfirmation.hidden = true;
    feedbackConfirmation.textContent = "";

    // Reset Yes and No buttons
    feedbackYesBtn.disabled = false;
    feedbackNoBtn.disabled = false;

    feedbackYesBtn.classList.remove("bg-accent-light", "border-accent-border");

    feedbackNoBtn.classList.remove("bg-accent-light", "border-accent-border");

    // Reset radio selections
    const radios = document.querySelectorAll('input[name="correct-label"]');

    radios.forEach(function (radio) {
      radio.checked = false;
    });

    // Reset submit button
    submitFeedbackBtn.disabled = false;
    submitFeedbackBtn.textContent = "Submit Feedback";
  }

  function resetPreviousPrediction() {
    // Clear previous prediction ID
    currentPredictionId = null;

    // Hide previous result sections
    resultSection.hidden = true;
    gradcamSection.hidden = true;
    feedbackSection.hidden = true;

    // Reset predicted class
    predictedClassEl.textContent = "";

    // Reset confidence
    confidenceValueEl.textContent = "";
    confidenceBarEl.style.width = "0%";

    // Reset progress bar accessibility value
    const progressBar = confidenceBarEl.parentElement;
    progressBar.setAttribute("aria-valuenow", "0");

    // Restore default result styling
    resultBox.className =
      "bg-light-surface border border-light-outline-variant rounded-md p-gutter-lg flex flex-col gap-gutter-md";

    predictedClassEl.className =
      "font-headline text-headline-lg text-light-primary";

    confidenceValueEl.className =
      "font-headline text-headline-lg text-light-primary tabular-nums";

    confidenceBarEl.className =
      "h-full bg-light-primary transition-all duration-state-change";

    // Clear old Grad-CAM overlay
    document.getElementById("gradcam-overlay").removeAttribute("src");

    // Reset feedback interface
    resetFeedback();

    // Reset Analyse button
    analyseBtn.disabled = false;
    analyseBtn.textContent = "Analyse X-ray";
  }

  function handleFile(file) {
    if (!file) return;

    const validTypes = ["image/jpeg", "image/png"];

    if (!validTypes.includes(file.type)) {
      uploadError.hidden = false;
      return;
    }

    uploadError.hidden = true;

    const reader = new FileReader();

    reader.onload = function (e) {
      resetPreviousPrediction();

      currentImageSrc = e.target.result;

      previewImage.src = currentImageSrc;
      gradcamOriginal.src = currentImageSrc;
      previewFilename.textContent = file.name;

      previewSection.hidden = false;
    };

    reader.readAsDataURL(file);
  }

  browseBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    fileInput.click();
  });

  dropZone.addEventListener("click", function () {
    fileInput.click();
  });

  dropZone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropZone.addEventListener("dragover", function (e) {
    e.preventDefault();
    dropZone.classList.add("bg-accent-light");
  });

  dropZone.addEventListener("dragleave", function () {
    dropZone.classList.remove("bg-accent-light");
  });

  dropZone.addEventListener("drop", function (e) {
    e.preventDefault();
    dropZone.classList.remove("bg-accent-light");

    if (e.dataTransfer && e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", function () {
    if (fileInput.files.length > 0) {
      handleFile(fileInput.files[0]);
    }
  });

  loadSampleBtn.addEventListener("click", function () {
    uploadError.hidden = true;

    currentImageSrc =
      "https://lh3.googleusercontent.com/aida/ALJJyrB3uhubU7DV85gbG2HQoLWHdeEcK4t7CgFJt8K4qE81fRAYwQbUmXaUFQ9-hESxD9zI2mQfyHx-3-iHbcVhYVCCuObhp9epQ3TrWTUAwGJmkZq2KOhKsIj5uqmcmzcgAp4ISDySLffvv5boypJIb7AcSEIcOWpWwFJh-CMO5m59cf3EXVtBFzs9t7FSOVogMmgjiQCb8bXsRaXuObtj2L8ehwv3QXbMdY7xcvDeHrNc3mxhQQS4Qc2S";

    previewImage.src = currentImageSrc;
    gradcamOriginal.src = currentImageSrc;
    previewFilename.textContent = "chest_xray_sample_04.jpg";

    previewSection.hidden = false;
    previewSection.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
    });
  });

  changeImageBtn.addEventListener("click", function () {
    fileInput.click();
  });

  removeImageBtn.addEventListener("click", function () {
    fileInput.value = "";

    previewSection.hidden = true;
    resultSection.hidden = true;
    gradcamSection.hidden = true;
    feedbackSection.hidden = true;

    resetFeedback();
  });

  analyseBtn.addEventListener("click", async function () {
    const file = fileInput.files[0];

    if (!file) {
      uploadError.textContent = "Please select an X-ray image first.";
      uploadError.hidden = false;
      return;
    }

    analyseBtn.disabled = true;
    analyseBtn.textContent = "Analysing...";

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      currentPredictionId = data.prediction_id;

      const label = data.predicted_class;
      const confidence = data.confidence;

      predictedClassEl.textContent = label;
      confidenceValueEl.textContent = confidence.toFixed(2) + "%";
      confidenceBarEl.style.width = confidence + "%";

      if (label === "NORMAL") {
        resultBox.className =
          "bg-normal-bg border border-normal-border rounded-md p-gutter-lg flex flex-col gap-gutter-md";
        predictedClassEl.className =
          "font-headline text-headline-lg text-normal-text";
        confidenceValueEl.className =
          "font-headline text-headline-lg text-normal-text tabular-nums";
        confidenceBarEl.className =
          "h-full bg-normal-text transition-all duration-state-change";
      } else {
        resultBox.className =
          "bg-pneumonia-bg border border-pneumonia-border rounded-md p-gutter-lg flex flex-col gap-gutter-md";
        predictedClassEl.className =
          "font-headline text-headline-lg text-pneumonia-text";
        confidenceValueEl.className =
          "font-headline text-headline-lg text-pneumonia-text tabular-nums";
        confidenceBarEl.className =
          "h-full bg-pneumonia-text transition-all duration-state-change";
      }

      gradcamOriginal.src = data.image_url;
      document.getElementById("gradcam-overlay").src = data.gradcam_url;

      resultSection.hidden = false;
      gradcamSection.hidden = false;
      feedbackSection.hidden = false;

      resetFeedback();
      resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (error) {
      alert(error.message);
    } finally {
      analyseBtn.disabled = false;
      analyseBtn.textContent = "Analyse X-ray";
    }
  });

  analyseAnotherBtn.addEventListener("click", function () {
    fileInput.value = "";

    previewSection.hidden = true;
    resultSection.hidden = true;
    gradcamSection.hidden = true;
    feedbackSection.hidden = true;

    resetFeedback();

    dropZone.scrollIntoView({
      behavior: "smooth",
      block: "center",
    });
  });

  feedbackYesBtn.addEventListener("click", async function () {
    if (!currentPredictionId) {
      alert("Please analyse an X-ray first.");
      return;
    }

    feedbackYesBtn.disabled = true;

    try {
      const response = await fetch("/feedback", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          prediction_id: currentPredictionId,
          is_correct: true,
          suggested_class: null,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to save feedback.");
      }

      correctionPanel.hidden = true;
      feedbackConfirmation.hidden = false;
      feedbackConfirmation.textContent =
        "Thank you. Your feedback has been recorded.";

      feedbackNoBtn.disabled = true;
    } catch (error) {
      alert(error.message);
    } finally {
      feedbackYesBtn.disabled = false;
    }
  });

  feedbackNoBtn.addEventListener("click", function () {
    resetFeedback();

    feedbackNoBtn.classList.add("bg-accent-light", "border-accent-border");

    correctionPanel.hidden = false;
  });

  submitFeedbackBtn.addEventListener("click", async function () {
    const selected = document.querySelector(
      'input[name="correct-label"]:checked',
    );

    if (!selected) {
      alert("Please select the correct class.");
      return;
    }

    if (!currentPredictionId) {
      alert("Please analyse an X-ray first.");
      return;
    }

    submitFeedbackBtn.disabled = true;
    submitFeedbackBtn.textContent = "Processing...";

    try {
      const response = await fetch("/feedback", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          prediction_id: currentPredictionId,
          is_correct: false,
          suggested_class: selected.value,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to submit feedback.");
      }

      correctionPanel.hidden = true;
      feedbackConfirmation.hidden = false;

      feedbackConfirmation.textContent =
        "Your feedback has been saved successfully.";

    } catch (error) {
      alert(error.message);
    } finally {
      submitFeedbackBtn.disabled = false;
      submitFeedbackBtn.textContent = "Submit Feedback";
    }
  });
})();
