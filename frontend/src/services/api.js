import axios from 'axios';

const API_BASE = '/api';

const client = axios.create({
  baseURL: API_BASE,
  headers: { 'Accept': 'application/json' },
  timeout: 60000,
});

export const api = {
  async getHealth() {
    const res = await client.get('/health');
    return res.data;
  },

  async getCategories() {
    const res = await client.get('/categories');
    return res.data;
  },

  async getModels() {
    const res = await client.get('/models');
    return res.data;
  },

  async getArtifactStatus() {
    const res = await client.get('/artifacts/status');
    return res.data;
  },

  async loadModel(modelType, category) {
    const res = await client.post(`/models/${modelType}/${category}/load`);
    return res.data;
  },

  async getStats() {
    const res = await client.get('/stats');
    return res.data;
  },

  async getInspections(params = {}) {
    const res = await client.get('/inspections', { params });
    return res.data;
  },

  async deleteInspection(id) {
    const res = await client.delete(`/inspections/${id}`);
    return res.data;
  },

  async clearInspections() {
    const res = await client.delete('/inspections');
    return res.data;
  },

  async inspectSurface(modelType, category, file, onProgress) {
    const formData = new FormData();
    formData.append('file', file);

    const res = await client.post(`/inspect/${modelType}/${category}`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: onProgress,
    });
    return res.data;
  },
};

export default api;
