// =====================================================
// NeuroSonic - Ana frontend mantik
// =====================================================

let selectedFile = null;       // File nesnesi
let selectedSample = null;     // string filename
let lastResult = null;

const $ = id => document.getElementById(id);
const fileInput = $("fileInput");
const uploadZone = $("uploadZone");
const sampleGrid = $("sampleGrid");
const analyzeBtn = $("analyzeBtn");

// ========= Ornek MR'lari yukle =========
async function loadSamples() {
  try {
    const r = await fetch("/samples");
    const list = await r.json();
    sampleGrid.innerHTML = list.map(s => {
      const lbl = s.filename.replace(/\.png$/, "").replace(/^\d+_/, "")
                            .replaceAll("_", " ");
      return `
        <div class="sample-tile" data-filename="${s.filename}">
          <img src="${s.url}" alt="${lbl}">
          <span>${lbl.toUpperCase()}</span>
        </div>`;
    }).join("");

    sampleGrid.querySelectorAll(".sample-tile").forEach(tile => {
      tile.addEventListener("click", () => selectSample(tile));
    });
  } catch (e) {
    console.error("samples yuklenemedi", e);
  }
}

function selectSample(tile) {
  sampleGrid.querySelectorAll(".sample-tile").forEach(t => t.classList.remove("active"));
  tile.classList.add("active");
  selectedSample = tile.dataset.filename;
  selectedFile = null;
  enableBtn(`Analiz et: ${selectedSample}`);
}

// ========= Dosya yukleme =========
fileInput.addEventListener("change", e => {
  if (e.target.files.length > 0) {
    selectedFile = e.target.files[0];
    selectedSample = null;
    sampleGrid.querySelectorAll(".sample-tile").forEach(t => t.classList.remove("active"));
    enableBtn(`Analiz et: ${selectedFile.name}`);
  }
});

["dragenter","dragover"].forEach(ev =>
  uploadZone.addEventListener(ev, e => { e.preventDefault(); uploadZone.classList.add("drag"); })
);
["dragleave","drop"].forEach(ev =>
  uploadZone.addEventListener(ev, e => { e.preventDefault(); uploadZone.classList.remove("drag"); })
);
uploadZone.addEventListener("drop", e => {
  if (e.dataTransfer.files.length > 0) {
    selectedFile = e.dataTransfer.files[0];
    selectedSample = null;
    enableBtn(`Analiz et: ${selectedFile.name}`);
  }
});

function enableBtn(label) {
  analyzeBtn.disabled = false;
  analyzeBtn.querySelector(".btn-text").textContent = "▶ " + label;
}
function disableBtn(label) {
  analyzeBtn.disabled = true;
  analyzeBtn.querySelector(".btn-text").textContent = label;
}

// ========= Analiz =========
analyzeBtn.addEventListener("click", async () => {
  analyzeBtn.classList.add("loading");
  analyzeBtn.disabled = true;
  analyzeBtn.querySelector(".btn-text").textContent = "Analiz ediliyor...";

  try {
    let resp;
    if (selectedFile) {
      const fd = new FormData();
      fd.append("image", selectedFile);
      resp = await fetch("/api/analyze", { method: "POST", body: fd });
    } else if (selectedSample) {
      resp = await fetch("/api/analyze-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: selectedSample })
      });
    }
    const data = await resp.json();
    if (!data.ok) throw new Error(data.error || "Bilinmeyen hata");

    lastResult = data;
    renderResults(data);
    document.getElementById("results").style.display = "block";
    document.getElementById("results").scrollIntoView({ behavior: "smooth", block: "start" });

  } catch (err) {
    alert("Hata: " + err.message);
    console.error(err);
  } finally {
    analyzeBtn.classList.remove("loading");
    analyzeBtn.disabled = false;
    analyzeBtn.querySelector(".btn-text").textContent = "▶ Yeniden Analiz Et";
  }
});

// ========= Sonuclari render et =========
function renderResults(d) {

  // Resimler
  $("imgOriginal").src = d.images.original;
  $("imgEnhanced").src = d.images.enhanced;
  $("imgMask").src = d.images.brain_mask;
  $("imgSegment").src = d.images.segmentation;

  // Skor kartlari
  const diag = d.diagnosis;
  $("diagVerdict").textContent = diag.verdict;
  $("probValue").textContent = (diag.ms_probability * 100).toFixed(1) + "%";
  $("probFill").style.width = (diag.ms_probability * 100) + "%";
  $("diagCard").className = "score-card " + diag.verdict_color;

  const totalArea = d.lesions.reduce((s, L) => s + L.area_mm2, 0);
  $("lesionCount").textContent = d.lesion_count;
  $("lesionTotalArea").textContent = `Toplam yük: ${totalArea.toFixed(1)} mm²`;

  $("jaccardValue").textContent = (d.jaccard * 100).toFixed(1) + "%";
  $("soundVoices").textContent = d.sound.voices.length + " ses";
  $("soundTempo").textContent = d.sound.tempo_bpm + " BPM";

  // Kriterler
  const list = $("criteriaList");
  list.innerHTML = Object.entries(diag.criteria).map(([name, met]) => `
    <li class="${met ? 'met' : ''}">
      <span class="ico">${met ? '✓' : '·'}</span>
      <span>${name}</span>
    </li>
  `).join("");
  $("criteriaCount").textContent = `${diag.criteria_met}/${diag.criteria_total}`;

  // Ozellikler
  const maxImp = Math.max(...diag.top_features.map(f => f.importance), 0.001);
  $("featureList").innerHTML = diag.top_features.map(f => `
    <div class="feature-row">
      <span class="name">${f.name}</span>
      <div class="bar"><div style="width:${(f.importance/maxImp*100).toFixed(0)}%"></div></div>
      <span class="val">${f.value}</span>
    </div>
  `).join("");

  // Lezyon tablo
  const tbody = $("lesionTbody");
  if (d.lesions.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; padding:24px; color:var(--txt-2)">Lezyon tespit edilmedi (sağlıklı bulgu).</td></tr>`;
  } else {
    tbody.innerHTML = d.lesions.map((L, i) => {
      const v = d.sound.voices[i];
      return `
        <tr>
          <td class="num">#${L.id}</td>
          <td>${L.region}</td>
          <td class="num">${L.area_mm2}</td>
          <td class="num">${L.perimeter}</td>
          <td class="num">${L.eccentricity}</td>
          <td class="num">${L.mean_intensity}</td>
          <td class="num">${v ? v.freq + ' Hz' : '–'}</td>
        </tr>
      `;
    }).join("");
  }

  // Sonifikasyon
  $("soundNarrative").textContent = d.sound.narrative;
  const cloud = $("voiceCloud");
  cloud.innerHTML = d.sound.voices.map(v => `
    <span class="voice-chip" data-id="${v.id}">${v.label} · ${v.freq} Hz</span>
  `).join("");

  // Ses motorunu hazirla
  if (window.NeuroSound) {
    window.NeuroSound.load(d.sound);
  }
}

// ========= Acilis =========
loadSamples();
disableBtn("Görüntü seçin");
