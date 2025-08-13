(() => {
  const API = window.location.origin; // same host by default
  document.getElementById('apiBase').textContent = API;

  // Tabs
  const screenTab = document.getElementById('tab-screen');
  const indexTab = document.getElementById('tab-index');
  const screenSection = document.getElementById('screen-section');
  const indexSection = document.getElementById('index-section');
  function setTab(which) {
    if (which === 'screen') {
      screenTab.classList.add('active');
      indexTab.classList.remove('active');
      screenSection.classList.remove('hidden');
      indexSection.classList.add('hidden');
    } else {
      indexTab.classList.add('active');
      screenTab.classList.remove('active');
      indexSection.classList.remove('hidden');
      screenSection.classList.add('hidden');
    }
  }
  screenTab.onclick = () => setTab('screen');
  indexTab.onclick = () => setTab('index');

  // Elements (screen)
  const dropzone = document.getElementById('dropzone');
  const chooseFile = document.getElementById('chooseFile');
  const fileInput = document.getElementById('fileInput');
  const withReport = document.getElementById('withReport');
  const screenBtn = document.getElementById('screenBtn');
  const spinner = document.getElementById('spinner');
  const resultCard = document.getElementById('result');
  const summary = document.getElementById('summary');
  const matchesTable = document.getElementById('matchesTable').querySelector('tbody');
  const reportLinkWrap = document.getElementById('reportLinkWrap');
  const reportLink = document.getElementById('reportLink');

  let selectedFile = null;

  const acceptMimes = new Set([
    'application/pdf',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
  ]);

  function setDragging(dz, on) {
    dz.classList.toggle('drag', !!on);
  }
  function wireDrop(dz, input, onSelect) {
    dz.addEventListener('dragover', e => { e.preventDefault(); setDragging(dz, true); });
    dz.addEventListener('dragleave', e => { setDragging(dz, false); });
    dz.addEventListener('drop', e => {
      e.preventDefault();
      setDragging(dz, false);
      const f = e.dataTransfer.files[0];
      if (!f) return;
      onSelect(f);
    });
    input.addEventListener('change', () => {
      if (input.files && input.files[0]) onSelect(input.files[0]);
    });
  }

  function selectFile(f, btn, dz) {
    selectedFile = f;
    btn.disabled = false;
    dz.querySelector('.dz-content').innerHTML = '<strong>Selected:</strong> ' + escapeHtml(f.name);
  }

  function escapeHtml(s){ return s.replace(/[&<>"']/g,m=>({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;' }[m])); }

  wireDrop(dropzone, fileInput, (f) => selectFile(f, screenBtn, dropzone));
  chooseFile.onclick = () => fileInput.click();

  // Index tab elements
  const dropzone2 = document.getElementById('dropzone2');
  const chooseFile2 = document.getElementById('chooseFile2');
  const fileInput2 = document.getElementById('fileInput2');
  const indexBtn = document.getElementById('indexBtn');
  const spinner2 = document.getElementById('spinner2');
  const indexMsg = document.getElementById('indexMsg');

  wireDrop(dropzone2, fileInput2, (f) => selectFile(f, indexBtn, dropzone2));
  chooseFile2.onclick = () => fileInput2.click();

  async function upload(endpoint) {
    if (!selectedFile) return;
    const fd = new FormData();
    fd.append('file', selectedFile, selectedFile.name);
    const res = await fetch(API + endpoint, { method: 'POST', body: fd });
    if (!res.ok) throw new Error('Request failed: ' + res.status);
    return res.json();
  }

  screenBtn.onclick = async () => {
    if (!selectedFile) return;
    screenBtn.disabled = true; spinner.classList.remove('hidden');
    resultCard.classList.add('hidden'); reportLinkWrap.classList.add('hidden');
    try {
      const endpoint = withReport.checked ? '/screen_with_report' : '/screen';
      const data = await upload(endpoint);
      // Build summary
      summary.innerHTML = '';
      const overall = badge('Overall', (data.overall_similarity ?? data.overall ?? 0) + '%');
      const decision = badge('Decision', (data.decision || 'n/a'), decisionClass(data.decision));
      summary.appendChild(overall);
      summary.appendChild(decision);
      // Report link
      if (data.report_path) {
        const fname = data.report_path.split('/').pop();
        const url = '/reports/' + fname; // served via FastAPI static
        reportLink.href = url;
        reportLinkWrap.classList.remove('hidden');
      }
      // Top matches
      matchesTable.innerHTML = '';
      (data.top_matches || []).forEach((m, i) => {
        const tr = document.createElement('tr');
        tr.innerHTML = '<td>'+(i+1)+'</td>' +
          '<td>'+ escapeHtml(m.filename || m.doc_id || '') +'</td>' +
          '<td class="num">'+ (m.overall ?? 0) +'</td>' +
          '<td class="num">'+ (m.lexical ?? 0) +'</td>' +
          '<td class="num">'+ (m.semantic ?? 0) +'</td>';
        matchesTable.appendChild(tr);
      });
      resultCard.classList.remove('hidden');
    } catch (e) {
      alert(e.message);
    } finally {
      spinner.classList.add('hidden'); screenBtn.disabled = false;
    }
  };

  function badge(k, v, extra=''){ const el = document.createElement('span'); el.className = 'badge ' + extra; el.textContent = k+': '+v; return el; }
  function decisionClass(d){
    if (d === 'plagiarized_likely') return 'danger';
    if (d === 'needs_review') return 'warn';
    if (d === 'unique') return 'success';
    return '';
  }

  // Index tab
  indexBtn.onclick = async () => {
    if (!selectedFile) return;
    indexBtn.disabled = true; spinner2.classList.remove('hidden');
    indexMsg.classList.add('hidden'); indexMsg.textContent='';
    try {
      const data = await upload('/index');
      indexMsg.textContent = 'Added to corpus: ' + (selectedFile.name);
      indexMsg.classList.remove('hidden');
    } catch (e) {
      alert(e.message);
    } finally {
      spinner2.classList.add('hidden'); indexBtn.disabled = false;
    }
  };
})();