import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import './App.css';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000/api';

function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [latency, setLatency] = useState(null);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const sendMessage = async (e) => {
    e.preventDefault();
    if (!input.trim() || loading) return;

    const userMessage = input.trim();
    setInput('');
    setLoading(true);

    // Add user message
    const newUserMessage = {
      type: 'user',
      text: userMessage,
      timestamp: new Date()
    };
    setMessages(prev => [...prev, newUserMessage]);

    try {
      const startTime = Date.now();
      const response = await axios.post(`${API_URL}/chat`, {
        message: userMessage
      });

      const endTime = Date.now();
      const responseLatency = response.data.latency_ms || (endTime - startTime);
      setLatency(responseLatency);

      // Add assistant response
      const assistantMessage = {
        type: 'assistant',
        text: response.data.response,
        intent: response.data.intent,
        entities: response.data.entities,
        relevantDocs: response.data.relevant_docs,
        latency: responseLatency,
        timestamp: new Date()
      };
      setMessages(prev => [...prev, assistantMessage]);
    } catch (error) {
      console.error('Error sending message:', error);
      const errorMessage = {
        type: 'error',
        text: 'Sorry, I encountered an error. Please try again.',
        timestamp: new Date()
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <div className="chat-container">
        <div className="chat-header">
          <h1>DormMate AI Helpdesk Assistant</h1>
          <p className="subtitle">GPU-Accelerated • Sub-500ms Latency</p>
          {latency && (
            <div className="latency-indicator">
              Last response: {latency.toFixed(0)}ms
            </div>
          )}
        </div>

        <div className="messages-container">
          {messages.length === 0 && (
            <div className="welcome-message">
              <h2>Welcome to DormMate!</h2>
              <p>Ask me anything about dormitory services, rules, or facilities.</p>
              <p className="example-queries">
                Try: "How do I reset my password?" or "Where is the dining hall?"
              </p>
            </div>
          )}

          {messages.map((msg, idx) => (
            <div key={idx} className={`message ${msg.type}`}>
              <div className="message-content">
                <div className="message-text">{msg.text}</div>
                {msg.type === 'assistant' && msg.intent && (
                  <div className="message-metadata">
                    <div className="intent-info">
                      <strong>Intent:</strong> {Object.keys(msg.intent).reduce((a, b) => 
                        msg.intent[a] > msg.intent[b] ? a : b
                      )}
                    </div>
                    {msg.latency && (
                      <div className="latency-info">
                        Response time: {msg.latency.toFixed(0)}ms
                      </div>
                    )}
                  </div>
                )}
                {msg.type === 'assistant' && msg.relevantDocs && msg.relevantDocs.length > 0 && (
                  <div className="relevant-docs">
                    <strong>Relevant Information:</strong>
                    <ul>
                      {msg.relevantDocs.slice(0, 3).map((doc, i) => (
                        <li key={i}>{doc.text}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="message assistant">
              <div className="message-content">
                <div className="loading-dots">
                  <span></span>
                  <span></span>
                  <span></span>
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        <form onSubmit={sendMessage} className="input-container">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question..."
            className="message-input"
            disabled={loading}
          />
          <button type="submit" className="send-button" disabled={loading || !input.trim()}>
            Send
          </button>
        </form>
      </div>
    </div>
  );
}

export default App;

