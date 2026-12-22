import { useEffect, useRef, useState } from 'react'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:3000'

function readAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result)
    reader.onerror = () => reject(new Error('Could not read the image file'))
    reader.readAsDataURL(file)
  })
}

function ShapeClassifier() {
  const inputRef = useRef(null)
  const [preview, setPreview] = useState(null)
  const [fileName, setFileName] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  async function handleFile(file) {
    if (!file) return

    setError(null)
    setResult(null)

    try {
      const dataUrl = await readAsDataUrl(file)
      setPreview(dataUrl)
      setFileName(file.name)
      setLoading(true)

      const response = await fetch(`${API_URL}/predict/shapes`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: dataUrl }),
      })

      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(data.message ?? `Request failed (${response.status})`)
      }

      setResult(data)
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  function handleChange(event) {
    handleFile(event.target.files?.[0])
  }

  function handleDrop(event) {
    event.preventDefault()
    handleFile(event.dataTransfer.files?.[0])
  }

  function reset() {
    setPreview(null)
    setFileName('')
    setResult(null)
    setError(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  return (
    <section className="card">
      <h2>Shape Classifier</h2>
      <p className="subtitle">Upload an image and the model will predict its shape.</p>

      <div
        className="dropzone"
        onDragOver={(event) => event.preventDefault()}
        onDrop={handleDrop}
      >
        {preview ? (
          <img className="preview" src={preview} alt={fileName || 'Selected image'} />
        ) : (
          <p>Drag &amp; drop an image here, or click to choose one.</p>
        )}

        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          onChange={handleChange}
        />
      </div>

      {loading && <p className="status">Predicting…</p>}
      {error && <p className="error">{error}</p>}

      {result && (
        <div className="result">
          <h3>
            Prediction: <span className="label">{result.prediction}</span>
          </h3>
        </div>
      )}

      {preview && (
        <button type="button" className="reset" onClick={reset}>
          Clear
        </button>
      )}
    </section>
  )
}

const NUMERIC_FIELDS = [
  { name: 'hour', label: 'Hour (0–23)', placeholder: '0', min: 0, max: 23 },
  { name: 'temperature', label: 'Temperature (°C)', placeholder: '-5.2' },
  { name: 'humidity', label: 'Humidity (%)', placeholder: '37' },
  { name: 'wind_speed', label: 'Wind speed', placeholder: '2.2' },
  { name: 'visibility', label: 'Visibility', placeholder: '2000' },
  { name: 'dew_point_temperature', label: 'Dew point temp.', placeholder: '-17.6' },
  { name: 'solar_radiation', label: 'Solar radiation', placeholder: '0' },
  { name: 'rainfall', label: 'Rainfall', placeholder: '0' },
  { name: 'snowfall', label: 'Snowfall', placeholder: '0' },
]

const OPTIONAL_EMPTY = {
  date: '01/12/2017',
  hour: '',
  temperature: '',
  humidity: '',
  wind_speed: '',
  visibility: '',
  dew_point_temperature: '',
  solar_radiation: '',
  rainfall: '',
  snowfall: '',
  seasons: '',
  holiday: '',
  work_hours: '',
}

function RegressionForm() {
  const [form, setForm] = useState(OPTIONAL_EMPTY)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  function updateField(name, value) {
    setForm((prev) => ({ ...prev, [name]: value }))
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setError(null)
    setResult(null)

    if (!form.date.trim()) {
      setError('Date is required (DD/MM/YYYY)')
      return
    }

    const payload = { date: form.date.trim() }
    for (const field of NUMERIC_FIELDS) {
      const raw = String(form[field.name]).trim()
      if (raw === '') continue
      const value = Number(raw)
      if (!Number.isFinite(value)) {
        setError(`Invalid value for ${field.label}`)
        return
      }
      payload[field.name] = value
    }
    if (form.seasons) payload.seasons = form.seasons
    if (form.holiday) payload.holiday = form.holiday
    if (form.work_hours) payload.work_hours = form.work_hours

    setLoading(true)
    try {
      const response = await fetch(`${API_URL}/predict/bike-rentals`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })

      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(data.message ?? `Request failed (${response.status})`)
      }
      setResult(data)
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  function reset() {
    setForm(OPTIONAL_EMPTY)
    setResult(null)
    setError(null)
  }

  return (
    <section className="card">
      <h2>Bike Rental Prediction</h2>
      <p className="subtitle">
        Enter the weather and time values to predict the number of rented bikes.
      </p>

      <form className="regression-form" onSubmit={handleSubmit}>
        <label className="field field-wide">
          <span>Date (DD/MM/YYYY)</span>
          <input
            type="text"
            value={form.date}
            onChange={(event) => updateField('date', event.target.value)}
            placeholder="01/12/2017"
          />
          <small className="hint">
            Training data range: 01/12/2017 – 30/11/2018
          </small>
        </label>

        <div className="grid">
          {NUMERIC_FIELDS.map((field) => (
            <label className="field" key={field.name}>
              <span>{field.label}</span>
              <input
                type="number"
                step="any"
                min={field.min}
                max={field.max}
                value={form[field.name]}
                onChange={(event) => updateField(field.name, event.target.value)}
                placeholder={field.placeholder}
              />
            </label>
          ))}

          <label className="field">
            <span>Season</span>
            <select
              value={form.seasons}
              onChange={(event) => updateField('seasons', event.target.value)}
            >
              <option value="">—</option>
              <option value="Winter">Winter</option>
              <option value="Spring">Spring</option>
              <option value="Summer">Summer</option>
              <option value="Autumn">Autumn</option>
            </select>
          </label>

          <label className="field">
            <span>Holiday</span>
            <select
              value={form.holiday}
              onChange={(event) => updateField('holiday', event.target.value)}
            >
              <option value="">—</option>
              <option value="No Holiday">No Holiday</option>
              <option value="Holiday">Holiday</option>
            </select>
          </label>

          <label className="field">
            <span>Work hours</span>
            <select
              value={form.work_hours}
              onChange={(event) => updateField('work_hours', event.target.value)}
            >
              <option value="">—</option>
              <option value="Yes">Yes</option>
              <option value="No">No</option>
            </select>
          </label>
        </div>

        <div className="actions">
          <button type="submit" className="primary" disabled={loading}>
            {loading ? 'Predicting…' : 'Predict'}
          </button>
          <button type="button" className="reset" onClick={reset}>
            Clear
          </button>
        </div>
      </form>

      {error && <p className="error">{error}</p>}

      {result && (
        <div className="result">
          <h3>
            Predicted rented bikes:{' '}
            <span className="label">{result.prediction.toFixed(1)}</span>
          </h3>
        </div>
      )}
    </section>
  )
}

function parseValues(text) {
  return text
    .split(/[\s,;]+/)
    .map((part) => part.trim())
    .filter(Boolean)
    .map(Number)
}

async function fetchExampleValues() {
  const response = await fetch(`${API_URL}/predict/bike-stands/example`)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(data.message ?? `Request failed (${response.status})`)
  }
  return data.values ?? []
}

function BikeStandsForecast() {
  const [text, setText] = useState('')
  const [model, setModel] = useState('gru')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [exampleLoading, setExampleLoading] = useState(false)
  const parsedValues = parseValues(text)

  async function loadExample() {
    setExampleLoading(true)
    setError(null)
    try {
      const values = await fetchExampleValues()
      setText(values.join(', '))
      setResult(null)
    } catch (err) {
      setError(err.message || 'Could not load example values')
    } finally {
      setExampleLoading(false)
    }
  }

  useEffect(() => {
    let cancelled = false
    fetchExampleValues()
      .then((values) => {
        if (!cancelled) setText(values.join(', '))
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || 'Could not load example values')
      })
    return () => {
      cancelled = true
    }
  }, [])

  async function handleSubmit(event) {
    event.preventDefault()
    setError(null)
    setResult(null)

    if (parsedValues.length !== 186) {
      setError(`Enter exactly 186 values (got ${parsedValues.length})`)
      return
    }
    if (!parsedValues.every((value) => Number.isFinite(value))) {
      setError('All values must be valid numbers')
      return
    }

    setLoading(true)
    try {
      const response = await fetch(
        `${API_URL}/predict/bike-stands?model=${encodeURIComponent(model)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ values: parsedValues }),
        },
      )
      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(data.message ?? `Request failed (${response.status})`)
      }
      setResult(data)
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="card">
      <h2>Bike Stands Forecast ({model.toUpperCase()})</h2>
      <p className="subtitle">
        Enter 186 chronologically ordered <code>available_bike_stands</code>{' '}
        values (oldest → newest). The univariate{' '}
        {model === 'lstm' ? 'LSTM' : 'GRU'} model predicts the next value.
      </p>

      <form className="forecast-form" onSubmit={handleSubmit}>
        <label className="field">
          <span>Prediction model</span>
          <select
            value={model}
            onChange={(event) => {
              setModel(event.target.value)
              setResult(null)
              setError(null)
            }}
          >
            <option value="gru">GRU (default)</option>
            <option value="lstm">LSTM</option>
          </select>
        </label>

        <label className="field">
          <span>
            Values (comma or space separated) — {parsedValues.length} / 186
          </span>
          <textarea
            rows={5}
            value={text}
            onChange={(event) => setText(event.target.value)}
            placeholder="12, 14, 13, ..."
          />
        </label>

        <div className="actions">
          <button type="submit" className="primary" disabled={loading}>
            {loading ? 'Predicting…' : `Predict with ${model.toUpperCase()}`}
          </button>
          <button
            type="button"
            className="reset"
            onClick={loadExample}
            disabled={exampleLoading}
          >
            {exampleLoading ? 'Loading…' : 'Load example'}
          </button>
          <button
            type="button"
            className="reset"
            onClick={() => {
              setText('')
              setResult(null)
              setError(null)
            }}
          >
            Clear
          </button>
        </div>
      </form>

      {error && <p className="error">{error}</p>}

      {result && (
        <div className="result">
          <h3>
            Predicted next available_bike_stands:{' '}
            <span className="label">{result.prediction.toFixed(2)}</span>
          </h3>
          <p>Model used: {model.toUpperCase()}</p>
        </div>
      )}
    </section>
  )
}

const BIKE_RENTAL_BATCH_EXAMPLE = JSON.stringify(
  [
    {
      date: '01/12/2017',
      hour: 0,
      temperature: -5.2,
      humidity: 37,
      wind_speed: 2.2,
      visibility: 2000,
      dew_point_temperature: -17.6,
      solar_radiation: 0,
      rainfall: 0,
      snowfall: 0,
      seasons: 'Winter',
      holiday: 'No Holiday',
      work_hours: 'Yes',
    },
    {
      date: '01/12/2017',
      hour: 1,
      temperature: -5.5,
      humidity: 38,
      wind_speed: 0.8,
      visibility: 2000,
      dew_point_temperature: -17.6,
      solar_radiation: 0,
      rainfall: 0,
      snowfall: 0,
      seasons: 'Winter',
      holiday: 'No Holiday',
      work_hours: 'Yes',
    },
    {
      date: '01/12/2017',
      hour: 2,
      temperature: -6.0,
      humidity: 39,
      wind_speed: 1.0,
      visibility: 2000,
      dew_point_temperature: -17.7,
      solar_radiation: 0,
      rainfall: 0,
      snowfall: 0,
      seasons: 'Winter',
      holiday: 'No Holiday',
      work_hours: 'Yes',
    },
  ],
  null,
  2,
)

function ShapeBatchClassifier() {
  const inputRef = useRef(null)
  const [previews, setPreviews] = useState([])
  const [predictions, setPredictions] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  async function handleChange(event) {
    const files = Array.from(event.target.files ?? [])
    if (!files.length) return

    setError(null)
    setPredictions(null)
    setLoading(true)
    try {
      const prepared = await Promise.all(
        files.map(async (file) => ({
          name: file.name,
          dataUrl: await readAsDataUrl(file),
        })),
      )
      setPreviews(prepared)

      const response = await fetch(`${API_URL}/predict/shapes/batch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          samples: prepared.map(({ dataUrl }) => ({ image_base64: dataUrl })),
        }),
      })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(data.message ?? `Request failed (${response.status})`)
      }
      setPredictions(
        prepared.map((item, index) => ({
          name: item.name,
          prediction: data.predictions[index],
        })),
      )
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  function reset() {
    setPreviews([])
    setPredictions(null)
    setError(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  return (
    <section className="card">
      <h2>Shape Classifier — Batch</h2>
      <p className="subtitle">
        Select multiple images to classify them in one request.
      </p>

      <div className="dropzone">
        <p>Choose one or more images.</p>
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          multiple
          onChange={handleChange}
        />
      </div>

      {loading && <p className="status">Predicting…</p>}
      {error && <p className="error">{error}</p>}

      {previews.length > 0 && (
        <div className="result">
          <h3>Results ({previews.length})</h3>
          <div className="grid">
            {previews.map((item, index) => (
              <figure className="batch-item" key={`${item.name}-${index}`}>
                <img
                  className="preview"
                  src={item.dataUrl}
                  alt={item.name}
                />
                <figcaption>
                  {predictions ? (
                    <>
                      <span className="label">
                        {predictions[index]?.prediction}
                      </span>
                      <br />
                      <small>{item.name}</small>
                    </>
                  ) : (
                    item.name
                  )}
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
      )}

      {previews.length > 0 && (
        <button type="button" className="reset" onClick={reset}>
          Clear
        </button>
      )}
    </section>
  )
}

function RegressionBatchForm() {
  const [text, setText] = useState(BIKE_RENTAL_BATCH_EXAMPLE)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  async function handleSubmit(event) {
    event.preventDefault()
    setError(null)
    setResult(null)

    let samples
    try {
      samples = JSON.parse(text)
    } catch (err) {
      setError(`Invalid JSON: ${err.message}`)
      return
    }
    if (!Array.isArray(samples) || samples.length === 0) {
      setError('Enter a non-empty JSON array of sample objects')
      return
    }
    if (!samples.every((sample) => sample && typeof sample === 'object' && !Array.isArray(sample))) {
      setError('Each sample must be a JSON object with raw input fields')
      return
    }

    setLoading(true)
    try {
      const response = await fetch(`${API_URL}/predict/bike-rentals/batch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ samples }),
      })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(data.message ?? `Request failed (${response.status})`)
      }
      setResult(data.predictions)
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="card">
      <h2>Bike Rental Prediction — Batch</h2>
      <p className="subtitle">
        Paste a JSON array of raw bike_data rows. Predictions are returned in the
        same order.
      </p>

      <form className="forecast-form" onSubmit={handleSubmit}>
        <label className="field">
          <span>Samples (JSON array)</span>
          <textarea
            rows={12}
            value={text}
            onChange={(event) => setText(event.target.value)}
          />
        </label>

        <div className="actions">
          <button type="submit" className="primary" disabled={loading}>
            {loading ? 'Predicting…' : 'Predict batch'}
          </button>
          <button
            type="button"
            className="reset"
            onClick={() => {
              setText(BIKE_RENTAL_BATCH_EXAMPLE)
              setResult(null)
              setError(null)
            }}
          >
            Load example
          </button>
          <button
            type="button"
            className="reset"
            onClick={() => {
              setText('')
              setResult(null)
              setError(null)
            }}
          >
            Clear
          </button>
        </div>
      </form>

      {error && <p className="error">{error}</p>}

      {result && (
        <div className="result">
          <h3>Batch predictions ({result.length})</h3>
          <ol>
            {result.map((value, index) => (
              <li key={index}>
                Sample {index + 1}: <strong>{value.toFixed(2)}</strong>
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  )
}

function BikeStandsBatchForecast() {
  const [text, setText] = useState('')
  const [model, setModel] = useState('gru')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [exampleLoading, setExampleLoading] = useState(false)

  const sequences = text
    .split(/\r?\n/)
    .map((line) => parseValues(line))
    .filter((values) => values.length > 0)

  async function loadExample() {
    setExampleLoading(true)
    setError(null)
    try {
      const values = await fetchExampleValues()
      setText(values.join(', '))
      setResult(null)
    } catch (err) {
      setError(err.message || 'Could not load example values')
    } finally {
      setExampleLoading(false)
    }
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setError(null)
    setResult(null)

    if (sequences.length === 0) {
      setError('Enter at least one sequence (one sequence per line)')
      return
    }
    const badIndex = sequences.findIndex((values) => values.length !== 186)
    if (badIndex !== -1) {
      setError(
        `Sequence ${badIndex + 1}: enter exactly 186 values (got ${sequences[badIndex].length})`,
      )
      return
    }
    if (sequences.some((values) => !values.every((value) => Number.isFinite(value)))) {
      setError('All values must be valid numbers')
      return
    }

    setLoading(true)
    try {
      const response = await fetch(
        `${API_URL}/predict/bike-stands/batch?model=${encodeURIComponent(model)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ samples: sequences }),
        },
      )
      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(data.message ?? `Request failed (${response.status})`)
      }
      setResult(data.predictions)
    } catch (err) {
      setError(err.message || 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="card">
      <h2>Bike Stands Forecast — Batch ({model.toUpperCase()})</h2>
      <p className="subtitle">
        Paste one sequence of 186 comma/space separated values per line. Each
        line produces one prediction.
      </p>

      <form className="forecast-form" onSubmit={handleSubmit}>
        <label className="field">
          <span>Model</span>
          <select
            value={model}
            onChange={(event) => {
              setModel(event.target.value)
              setResult(null)
              setError(null)
            }}
          >
            <option value="gru">GRU (default)</option>
            <option value="lstm">LSTM</option>
          </select>
        </label>

        <label className="field">
          <span>
            Sequences (one per line) — {sequences.length} loaded
          </span>
          <textarea
            rows={8}
            value={text}
            onChange={(event) => setText(event.target.value)}
            placeholder="12, 14, 13, ... (186 values)"
          />
        </label>

        <div className="actions">
          <button type="submit" className="primary" disabled={loading}>
            {loading ? 'Predicting…' : `Predict batch with ${model.toUpperCase()}`}
          </button>
          <button
            type="button"
            className="reset"
            onClick={loadExample}
            disabled={exampleLoading}
          >
            {exampleLoading ? 'Loading…' : 'Load example'}
          </button>
          <button
            type="button"
            className="reset"
            onClick={() => {
              setText('')
              setResult(null)
              setError(null)
            }}
          >
            Clear
          </button>
        </div>
      </form>

      {error && <p className="error">{error}</p>}

      {result && (
        <div className="result">
          <h3>Batch predictions ({result.length})</h3>
          <ol>
            {result.map((value, index) => (
              <li key={index}>
                Sequence {index + 1}: <strong>{value.toFixed(2)}</strong>
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  )
}

function App() {
  return (
    <main className="page">
      <h1>ML Predictions</h1>
      <ShapeClassifier />
      <RegressionForm />
      <BikeStandsForecast />
      <ShapeBatchClassifier />
      <RegressionBatchForm />
      <BikeStandsBatchForecast />
    </main>
  )
}

export default App
