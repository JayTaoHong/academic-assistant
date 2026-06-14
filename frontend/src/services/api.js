import axios from 'axios';

export const API_BASE_URL = 'http://localhost:8000/api/v1';

export const api = {
  listLiteratures: (query = '') => axios.get(`${API_BASE_URL}/literature`, {
    params: query ? { q: query } : {},
  }),
  getLiterature: (id) => axios.get(`${API_BASE_URL}/literature/${id}`),
  updateLiterature: (id, payload) => axios.patch(`${API_BASE_URL}/literature/${id}`, payload),
  reparseLiterature: (id) => axios.post(`${API_BASE_URL}/literature/${id}/reparse`),
  uploadPdf: (formData) => axios.post(`${API_BASE_URL}/upload`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }),
  sendChat: (payload) => axios.post(`${API_BASE_URL}/chat`, payload),
  generateReview: (payload) => axios.post(`${API_BASE_URL}/review`, payload),
  runRagEval: (payload) => axios.post(`${API_BASE_URL}/evals/rag`, payload),
  createSession: (payload) => axios.post(`${API_BASE_URL}/sessions`, payload),
  listSessions: (userId) => axios.get(`${API_BASE_URL}/sessions`, {
    params: { user_id: userId },
  }),
  getSession: (id) => axios.get(`${API_BASE_URL}/sessions/${id}`),
  updateSession: (id, payload) => axios.patch(`${API_BASE_URL}/sessions/${id}`, payload),
  deleteSession: (id) => axios.delete(`${API_BASE_URL}/sessions/${id}`),
};
