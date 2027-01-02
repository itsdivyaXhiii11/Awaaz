/* Progressive enhancement for the static Awaaz UI pages.
 * Talks to the stdlib backend in web_app.py (served from the same origin).
 * Pages keep working as design mockups when no backend is reachable. */
(function () {
  'use strict';

  function fileToB64(file) {
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onload = function () {
        var result = String(reader.result || '');
        resolve(result.indexOf(',') >= 0 ? result.split(',')[1] : result);
      };
      reader.onerror = function () { reject(new Error('Could not read ' + file.name)); };
      reader.readAsDataURL(file);
    });
  }

  function postJSON(url, payload) {
    return fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    }).then(function (resp) {
      return resp.json().then(function (data) {
        if (!resp.ok) throw new Error(data && data.error ? data.error : ('HTTP ' + resp.status));
        return data;
      });
    });
  }

  function getJSON(url) {
    return fetch(url).then(function (resp) {
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      return resp.json();
    });
  }

  function banner(el, text, kind) {
    if (!el) return;
    var colors = {
      ok: 'bg-factor-room/15 text-factor-room',
      warn: 'bg-warning/15 text-warning',
      error: 'bg-error/15 text-error'
    };
    el.classList.remove('hidden');
    el.className = 'text-body-sm font-label px-gutter-md py-gutter-xs rounded-full ' +
      (colors[kind] || colors.ok);
    el.textContent = text;
  }

  function setText(id, text) {
    var el = document.getElementById(id);
    if (el) el.textContent = text;
  }

  /* ---------------- Analyse page ---------------- */
  var analyseInput = document.getElementById('audio-file-input');
  if (analyseInput && document.getElementById('details-content')) {
    var origHandle = window.handleFileSelect;
    window.handleFileSelect = async function (input) {
      if (origHandle) origHandle.call(this, input);
      var file = input.files && input.files[0];
      if (!file || !/\.(wav|mp3|flac|m4a)$/i.test(file.name)) return;
      var status = document.getElementById('validation-banner');
      if (window.setAnalysisState) window.setAnalysisState('loading');
      try {
        var res = await postJSON('/api/analyse', {
          audio_b64: await fileToB64(file),
          filename: file.name
        });
        setText('details-content', 'Transcript: ' + (res.transcript || '(no speech decoded)'));
        setText('details-speaker', 'Estimated voice: ' + res.gender +
          (res.f0_hz ? ' (median F0 ' + res.f0_hz + ' Hz)' : ''));
        setText('details-style', 'Estimated style: ' + res.style);
        setText('details-room', res.rt60_sec != null
          ? 'Estimated RT60: ' + res.rt60_sec + ' s'
          : 'Estimated RT60: n/a (no clear decay found)');
        ['details-content', 'details-speaker', 'details-style', 'details-room'].forEach(function (id) {
          var el = document.getElementById(id);
          if (el) el.classList.remove('hidden');
        });
        if (res.warning) banner(status, res.warning, 'warn');
        else banner(status, 'Analysed: ' + file.name, 'ok');
        if (window.setAnalysisState) window.setAnalysisState('ready');
      } catch (err) {
        banner(status, 'Analysis failed: ' + err.message, 'error');
        if (window.setAnalysisState) window.setAnalysisState('error');
      }
    };
  }

  /* ---------------- Swap Lab page ---------------- */
  var swapBtn = document.getElementById('start-swap-btn');
  if (swapBtn && document.getElementById('file-a-name')) {
    var bench = swapBtn.closest('section');
    var msg = document.createElement('p');
    msg.id = 'awaaz-swap-msg';
    msg.className = 'hidden text-body-sm font-label px-gutter-md py-gutter-xs rounded-full';
    bench.appendChild(msg);

    var resultAudio = document.createElement('audio');
    resultAudio.id = 'awaaz-result-audio';
    resultAudio.controls = true;
    resultAudio.className = 'hidden w-full mt-2';
    var waveResult = document.getElementById('wave-result');
    if (waveResult) waveResult.parentElement.appendChild(resultAudio);

    window.runSwap = async function () {
      var inputA = document.getElementById('file-a-name').closest('section').querySelector('input[type=file]');
      var inputB = document.getElementById('file-b-name').closest('section').querySelector('input[type=file]');
      var fileA = inputA && inputA.files && inputA.files[0];
      var fileB = inputB && inputB.files && inputB.files[0];
      if (!fileA || !fileB) {
        banner(msg, 'Upload both Audio A (base) and Audio B (donor) to run a real swap.', 'warn');
        return;
      }
      var prog = document.getElementById('swap-progress');
      var btnText = document.getElementById('swap-btn-text');
      if (prog) prog.classList.remove('hidden');
      if (btnText) btnText.textContent = 'Swapping...';
      msg.classList.add('hidden');
      try {
        var factor = (document.getElementById('transfer-badge').textContent || 'room')
          .trim().toLowerCase();
        var res = await postJSON('/api/swap', {
          audio_a_b64: await fileToB64(fileA),
          audio_b_b64: await fileToB64(fileB),
          filename: fileA.name,
          factor: factor,
          alpha: 1.0
        });
        resultAudio.src = 'data:audio/wav;base64,' + res.audio_b64;
        resultAudio.classList.remove('hidden');
        if (window.drawBars) window.drawBars('wave-result', ['#7C4DFF', '#56D9E9'], 44, 1.3);
        banner(msg, 'Swapped ' + res.factor + ' from ' + fileB.name + ' into ' + fileA.name + '.', 'ok');
      } catch (err) {
        banner(msg, 'Swap failed: ' + err.message, 'error');
      } finally {
        if (prog) prog.classList.add('hidden');
        if (btnText) btnText.textContent = 'Start Swap';
      }
    };
  }

  /* ---------------- Room Changer page ---------------- */
  var roomBtn = document.querySelector('button[onclick="applyRoomChanges()"]');
  if (roomBtn) {
    var holder = document.createElement('div');
    holder.className = 'flex flex-col gap-gutter-xs pt-gutter-xs';
    holder.innerHTML =
      '<label class="flex flex-col gap-gutter-xs text-label-sm font-label">' +
      '  <span>Dry clip (wav / mp3 / flac / m4a)</span>' +
      '  <input id="awaaz-room-file" type="file" accept=".wav,.mp3,.flac,.m4a" ' +
      '    class="w-full text-body-sm rounded-md border border-light-outline dark:border-dark-outline p-1"/>' +
      '</label>' +
      '<p id="awaaz-room-msg" class="hidden text-body-sm font-label px-gutter-md py-gutter-xs rounded-full"></p>' +
      '<audio id="awaaz-room-audio" controls class="hidden w-full"></audio>';
    roomBtn.parentElement.insertBefore(holder, roomBtn);

    window.applyRoomChanges = async function () {
      var rev = Number(document.getElementById('reverb-slider').value) / 100;
      if (window.drawBars) window.drawBars('room-mod-wave', ['#10B981', '#56D9E9'], 42, 1.1 + rev);
      var input = document.getElementById('awaaz-room-file');
      var file = input && input.files && input.files[0];
      var msg = document.getElementById('awaaz-room-msg');
      if (!file) {
        banner(msg, 'Upload a dry clip to apply a room preset with real RIR convolution.', 'warn');
        return;
      }
      var preset = (document.getElementById('selected-room-label').textContent || 'small room').trim();
      var audioEl = document.getElementById('awaaz-room-audio');
      try {
        var res = await postJSON('/api/room', {
          audio_b64: await fileToB64(file),
          filename: file.name,
          preset: preset
        });
        audioEl.src = 'data:audio/wav;base64,' + res.audio_b64;
        audioEl.classList.remove('hidden');
        var d = res.details || {};
        banner(msg, 'Applied ' + (d.key || preset) + ' (room ' + (d.room_id || '?') +
          ', RT60 ' + (d.rt60 != null ? d.rt60 + ' s' : 'n/a') + ').', 'ok');
      } catch (err) {
        banner(msg, 'Room change failed: ' + err.message, 'error');
      }
    };
  }

  /* ---------------- Results page ---------------- */
  var placeholderBadge = document.getElementById('results-status-badge') ||
    Array.prototype.find.call(
      document.querySelectorAll('span'),
      function (el) {
        return (el.textContent || '').trim() === 'Prototype Placeholder Metrics' ||
          (el.textContent || '').trim() === 'Awaiting evaluation results';
      }
    );
  if (placeholderBadge) {
    var panel = document.createElement('section');
    panel.className = 'p-gutter-lg rounded-xl bg-light-surface-container/90 dark:bg-dark-surface-container/90 awaaz-glass border border-light-outline dark:border-dark-outline flex flex-col gap-gutter-sm';
    panel.innerHTML = '<h3 class="font-title text-title-lg">Live evaluation results</h3>' +
      '<p id="awaaz-results-status" class="text-body-sm text-light-on-surface-variant dark:text-dark-on-surface-variant">Loading results/ ...</p>' +
      '<div id="awaaz-results-body" class="text-body-sm overflow-x-auto"></div>';
    var main = placeholderBadge.closest('main') ||
      placeholderBadge.closest('div').parentElement;
    var metricsSection = main.querySelector('section[aria-label="Disentanglement metrics"]') ||
      main.children[1];
    main.insertBefore(panel, metricsSection);

    getJSON('/api/results').then(function (data) {
      var status = document.getElementById('awaaz-results-status');
      var body = document.getElementById('awaaz-results-body');
      if (!data.runs || !data.runs.length) {
        status.textContent = 'No evaluation results yet. After training, run src.eval --mode eval --prefix <run> to write results/<run>_report.json; this panel will then show the leakage matrix and comparison.';
        return;
      }
      placeholderBadge.textContent = 'Live evaluation results';
      status.textContent = 'Evaluated runs: ' + data.runs.join(', ');
      // Hide the illustrative cards/charts once real results are shown.
      if (metricsSection && metricsSection.parentElement === main) {
        metricsSection.classList.add('hidden');
        if (metricsSection.nextElementSibling) {
          metricsSection.nextElementSibling.classList.add('hidden');
        }
      }
      var run = data.runs.indexOf('final') >= 0 ? 'final' : data.runs[data.runs.length - 1];
      var report = data.reports[run] || {};
      var matrix = (report.probes && report.probes.matrix) || {};
      var factors = ['content', 'speaker', 'style', 'room'];
      var html = '<table class="w-full text-left border-collapse"><thead><tr><th class="p-1">Code \\ Probe</th>';
      factors.forEach(function (f) { html += '<th class="p-1 capitalize">' + f + '</th>'; });
      html += '</tr></thead><tbody>';
      factors.forEach(function (code) {
        html += '<tr><td class="p-1 font-mono">' + code + '</td>';
        factors.forEach(function (f) {
          var v = matrix[code] ? matrix[code][f] : null;
          html += '<td class="p-1 font-mono">' + (typeof v === 'number' ? v.toFixed(3) : '--') + '</td>';
        });
        html += '</tr>';
      });
      html += '</tbody></table>';
      html += '<p class="pt-2">Run: <strong>' + run + '</strong> (split=' + (report.split || '?') +
        ', clips=' + (report.n_clips != null ? report.n_clips : '?') + ')</p>';
      if (report.speaker_eer && typeof report.speaker_eer.eer === 'number') {
        html += '<p>Speaker EER: <span class="font-mono">' + report.speaker_eer.eer.toFixed(3) + '</span></p>';
      }
      if (report.audio_quality) {
        var parts = [];
        Object.keys(report.audio_quality).forEach(function (k) {
          var v = report.audio_quality[k];
          if (typeof v === 'number' && isFinite(v)) parts.push(k + '=' + v.toFixed(3));
        });
        if (parts.length) html += '<p>Audio quality: <span class="font-mono">' + parts.join(', ') + '</span></p>';
      }
      if (data.comparison_markdown) {
        html += '<pre class="whitespace-pre-wrap pt-2">' + data.comparison_markdown.replace(/[<>&]/g, function (c) {
          return ({ '<': '&lt;', '>': '&gt;', '&': '&amp;' })[c];
        }) + '</pre>';
      }
      html += '<p class="pt-2 text-body-sm">Metric cards above are the prototype layout; the table is read live from results/.</p>';
      body.innerHTML = html;
    }).catch(function (err) {
      document.getElementById('awaaz-results-status').textContent =
        'Backend not reachable (' + err.message + '). Run `python web_app.py` to load live results.';
    });
  }
})();
