import { useState } from 'react'

const API_URL = 'http://localhost:5000/predict'

const EXAMPLES = [
  {
    label: 'Angry, unresolved',
    text: "I have disputed this account with Equifax four separate times and every time they close the case without actually removing the error. This account is not mine and it has been on my report for over a year, tanking my credit score. I am about to lose a mortgage approval over this."
  },
  {
    label: 'Calm, resolved',
    text: "I wanted to follow up on my previous complaint. The credit bureau reached out and corrected the information on my report within a week. Thank you for the help resolving this."
  },
  {
    label: 'Confused, neutral',
    text: "I received a letter saying an inquiry was made on my credit report but I don't remember applying for anything recently. Can someone explain what this is and whether I need to do anything?"
  }
]

function ResultCard({ label, value, capitalize = true }) {
  return (
    <div className="result-card">
      <div className="k">{label}</div>
      <div className="v" style={{ textTransform: capitalize ? 'capitalize' : 'none' }}>{value}</div>
    </div>
  )
}

export default function App() {
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  async function handleAnalyze() {
    if (!text.trim()) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Something went wrong')
      setResult(data)
    } catch (err) {
      setError(
        err.message === 'Failed to fetch'
          ? 'Could not reach the API. Make sure the Flask backend is running on localhost:5000.'
          : err.message
      )
    } finally {
      setLoading(false)
    }
  }

  const priorityClass = result ? `priority-${result.priority}` : ''

  return (
    <div className="app">
      <div className="header">
        <div>
          <div className="tag">CFPB Complaint Triage</div>
          <h1>Sentiment &amp; Escalation Risk Checker</h1>
        </div>
        <div className="sub">TF-IDF + Logistic Regression</div>
      </div>

      <div className="panel">
        <label htmlFor="narrative">Paste a complaint narrative</label>
        <textarea
          id="narrative"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="e.g. I've been disputing an incorrect account on my credit report for months and nobody has fixed it..."
        />

        <div className="examples">
          {EXAMPLES.map((ex) => (
            <button
              key={ex.label}
              className="example-btn"
              onClick={() => setText(ex.text)}
              type="button"
            >
              {ex.label}
            </button>
          ))}
        </div>

        <div className="submit-row">
          <button className="analyze" onClick={handleAnalyze} disabled={loading || !text.trim()}>
            {loading ? 'Analyzing…' : 'Analyze complaint'}
          </button>
        </div>

        {error && <div className="error-box">{error}</div>}

        {result && (
          <div className="result">
            <div className={`priority-banner ${priorityClass}`}>
              <span>PRIORITY</span>
              <span>{result.priority.toUpperCase()}</span>
            </div>
            <ResultCard label="Sentiment" value={result.sentiment} />
            <ResultCard label="Escalation risk" value={result.escalation_risk} />
            <ResultCard
              label="Escalation probability"
              value={`${(result.escalation_probability * 100).toFixed(1)}%`}
              capitalize={false}
            />
            <ResultCard label="Recommended action" value={result.priority === 'urgent' ? 'Route to human agent' : result.priority === 'high' ? 'Flag for review' : 'Standard queue'} capitalize={false} />
          </div>
        )}
      </div>

      <div className="footnote">
        Model trained on 52,807 real CFPB credit-reporting complaints (Jan–Mar 2024). Sentiment
        labels are weak labels from VADER, not human-annotated ground truth. Escalation label is
        a proxy: "company took action" vs. "closed with explanation only." Treat outputs as a
        triage aid, not a certainty.
      </div>
    </div>
  )
}
