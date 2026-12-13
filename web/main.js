"use strict";
const byId = id => document.getElementById(id);
const fileInput = byId("file");
const modelSelect = byId("model");
const runButton = byId("run");
const sampleButton = byId("sample");
const message = byId("message");
const results = byId("results");
const drop = byId("drop");
const percent = number => (number * 100).toFixed(1) + "%";
const nameOf = label => label.replaceAll("_", " ").replace(/^./, first => first.toUpperCase());
let selectedFile;
let previewUrl;
let pending = false;
let loadingSample = false;
let lastSample;

function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
}

function refreshButton() {
    runButton.disabled = pending || loadingSample || !selectedFile || modelSelect.selectedOptions[0].disabled;
    sampleButton.disabled = fileInput.disabled = pending || loadingSample;
}

function pick(file, sample) {
    if (!file || pending) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    results.replaceChildren();
    selectedFile = file.size && file.size <= 10 * 1024 * 1024 ? file : undefined;
    byId("filename").hidden = !selectedFile;
    byId("filename").textContent = selectedFile ? file.name : "";
    byId("truth").hidden = !selectedFile || !sample;
    byId("truth").textContent = sample ? "Dataset label · " + nameOf(sample.label) : "";
    byId("preview").hidden = !selectedFile;
    byId("placeholder").hidden = !!selectedFile;
    if (selectedFile) {
        previewUrl = URL.createObjectURL(file);
        byId("preview").src = previewUrl;
        message.textContent = "Ready to run inspection.";
    } else {
        message.textContent = "Choose a readable image smaller than 10 MB.";
    }
    refreshButton();
}

fileInput.addEventListener("change", () => {
    pick(fileInput.files[0]);
    fileInput.value = "";
});
for (const event of ["dragover", "dragleave", "drop"]) {
    drop.addEventListener(event, action => {
        action.preventDefault();
        drop.classList.toggle("drag", event === "dragover");
        if (event === "drop") pick(action.dataTransfer.files[0]);
    });
}
modelSelect.addEventListener("change", refreshButton);

sampleButton.addEventListener("click", async () => {
    loadingSample = true;
    refreshButton();
    message.textContent = "Loading a held-out image…";
    try {
        const query = lastSample === undefined ? "" : "?exclude=" + lastSample;
        const response = await fetch("/api/test-image" + query);
        const sample = await response.json();
        if (!response.ok) throw new Error(sample.error);
        const image = await fetch(sample.url);
        if (!image.ok) throw new Error("Could not load the test image.");
        const blob = await image.blob();
        lastSample = sample.id;
        pick(new File([blob], "NEU-DET test image", {type: blob.type}), sample);
    } catch (error) {
        message.textContent = error.message || "Could not load a test image.";
    } finally {
        loadingSample = false;
        refreshButton();
    }
});

function renderPrediction(prediction) {
    const card = element("article", "", "prediction");
    const top = prediction.scores[0];
    const details = element("details");
    details.append(element("summary", "All class scores"));
    for (const score of prediction.scores) {
        const row = element("div", "", "score");
        row.append(element("span", nameOf(score.label)), element("span", percent(score.score)));
        details.append(row);
    }
    card.append(element("h3", prediction.name), element("strong", nameOf(top.label)),
        element("p", percent(top.score) + " confidence"),
        element("small", prediction.elapsed_ms.toFixed(1) + " ms inference"), details);
    return card;
}

byId("form").addEventListener("submit", async event => {
    event.preventDefault();
    if (runButton.disabled) return;
    pending = true;
    modelSelect.disabled = true;
    refreshButton();
    results.replaceChildren();
    message.textContent = "Running inference…";
    try {
        const response = await fetch("/api/classify?model=" + encodeURIComponent(modelSelect.value),
            {method: "POST", body: selectedFile});
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || "Inspection failed.");
        results.append(...payload.predictions.map(renderPrediction));
        message.textContent = payload.predictions.length > 1
            ? "Compare predictions and confidence for this image." : "Inspection complete.";
    } catch (error) {
        message.textContent = error instanceof SyntaxError ? "Inspection failed. Try again." : error.message;
    } finally {
        pending = false;
        modelSelect.disabled = false;
        refreshButton();
    }
});

function metricCard(model) {
    const card = element("article", "", "metric");
    card.append(element("h3", model.name));
    if (!model.benchmark) {
        card.append(element("p", "Benchmark unavailable"));
        return card;
    }
    const {accuracy, matrix, count} = model.benchmark;
    const exactPercent = value => (100 * value).toFixed(2) + "%";
    const ratio = (numerator, denominator) => denominator ? numerator / denominator : 0;
    const classMetrics = matrix.map((row, index) => {
        const actual = row.reduce((sum, value) => sum + value, 0);
        const predicted = matrix.reduce((sum, values) => sum + values[index], 0);
        const correct = row[index];
        return [ratio(correct, predicted), ratio(correct, actual), ratio(2 * correct, predicted + actual)];
    });
    card.append(element("div", exactPercent(accuracy), "accuracy"), element("p", "Accuracy · " + count + " test images"));
    const macro = element("dl", "", "macro");
    const metricNames = ["Precision", "Recall", "F1 score"];
    metricNames.forEach((label, column) => {
        const value = classMetrics.reduce((sum, row) => sum + row[column], 0) / classMetrics.length;
        macro.append(element("dt", "Macro " + label.toLowerCase()), element("dd", exactPercent(value)));
    });
    card.append(macro);
    const breakdown = element("details");
    breakdown.append(element("summary", "Per-class metrics"));
    const breakdownWrapper = element("div", "", "matrix");
    const breakdownTable = element("table");
    const breakdownHeader = breakdownTable.insertRow();
    ["Defect", ...metricNames].forEach(label => {
        const cell = element("th", label);
        cell.scope = "col";
        breakdownHeader.append(cell);
    });
    classMetrics.forEach((values, index) => {
        const row = breakdownTable.insertRow();
        const cell = element("th", nameOf(model.labels[index]));
        cell.scope = "row";
        row.append(cell, ...values.map(value => element("td", exactPercent(value))));
    });
    breakdownWrapper.append(breakdownTable);
    breakdown.append(breakdownWrapper);
    card.append(breakdown);
    const details = element("details");
    details.append(element("summary", "Confusion matrix"));
    const wrapper = element("div", "", "matrix");
    const table = element("table");
    table.append(element("caption", "Rows show actual classes. Columns show predictions."));
    const header = table.insertRow();
    header.append(element("th", "Class"));
    model.labels.forEach((label, index) => {
        const cell = element("th", String(index + 1));
        cell.title = nameOf(label);
        cell.scope = "col";
        header.append(cell);
    });
    matrix.forEach((values, index) => {
        const row = table.insertRow();
        const cell = element("th", (index + 1) + " " + nameOf(model.labels[index]));
        cell.scope = "row";
        row.append(cell);
        values.forEach((value, column) => row.append(element("td", String(value), column === index ? "hit" : "")));
    });
    wrapper.append(table);
    details.append(wrapper);
    card.append(details);
    return card;
}

async function loadCatalog() {
    const status = byId("online");
    modelSelect.options[0].disabled = true;
    refreshButton();
    try {
        const response = await fetch("/api/models");
        if (!response.ok) throw new Error("Catalog unavailable");
        const models = await response.json();
        const ready = models.filter(model => model.ready);
        status.textContent = ready.length + " / " + models.length + " models online";
        status.classList.toggle("live", ready.length > 0);
        modelSelect.options[0].disabled = ready.length !== models.length;
        models.forEach(model => {
            const option = new Option(model.name + (model.ready ? "" : " (offline)"), model.id);
            option.disabled = !model.ready;
            modelSelect.add(option);
        });
        if (modelSelect.options[0].disabled && ready.length) modelSelect.value = ready[0].id;
        if (!ready.length) message.textContent = "No models are online.";
        byId("metrics").append(...models.map(metricCard));
    } catch {
        status.textContent = "Service unavailable";
        message.textContent = "Could not load the inference service.";
    }
    refreshButton();
}

loadCatalog();
