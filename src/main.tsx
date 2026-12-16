import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'

// No StrictMode: its double-invoked effects would open the camera / run reconstruction twice.
createRoot(document.getElementById('root')!).render(<App />)
