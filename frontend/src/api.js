const API = import.meta.env.VITE_API_URL || (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1' ? '' : `http://${window.location.hostname}:8000`)

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds))

export async function getApi(path, options = {}) {
  let lastError
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      const response = await fetch(`${API}${path}`, options)
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}))
        const detail = payload.detail
        const message = typeof detail === 'string' ? detail : detail?.quality_issues?.join(' ') || detail?.error || `Request failed: ${response.status}`
        throw new Error(message)
      }
      return response.json()
    } catch (error) {
      lastError = error
      if (attempt < 2) await wait(500 * (attempt + 1))
    }
  }
  throw lastError
}

export async function postApi(path, body) {
  return getApi(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
}

export { API }
