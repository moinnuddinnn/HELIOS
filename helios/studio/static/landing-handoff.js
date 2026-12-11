'use strict';
// A single-use HttpOnly cookie is exchanged for the existing in-memory token.
(async function () {
  const url = new URL(location.href);
  if (url.searchParams.get('entry') !== 'welcome') return;
  url.searchParams.delete('entry');
  history.replaceState(null, '', url.pathname + url.search + url.hash);
  const form = document.getElementById('auth');
  const input = document.getElementById('token');
  const message = document.getElementById('message');
  if (!form || !input) return;
  try {
    const response = await fetch('/welcome/handoff', {method:'POST',credentials:'same-origin',cache:'no-store',headers:{'X-Helios-Handoff':'1'}});
    if (!response.ok) throw new Error('Access ticket expired. Enter your token here to continue.');
    const result = await response.json();
    if (input.value || document.getElementById('connection')?.textContent === 'Connected') return;
    input.value = result.token;
    form.requestSubmit();
  } catch (error) {
    if (message) message.textContent = error.message;
  }
})();
