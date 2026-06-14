import { useCallback, useEffect, useRef, useState } from 'react';
import { Box, Divider } from '@mui/material';
import ChatPanel from './components/ChatPanel';
import EvalDialog from './components/EvalDialog';
import LiteratureEditorDialog from './components/LiteratureEditorDialog';
import LiteraturePanel from './components/LiteraturePanel';
import ReviewDialog from './components/ReviewDialog';
import SessionPanel from './components/SessionPanel';
import { emptyStructuredNotes } from './constants/literature';
import { api } from './services/api';

const USER_ID = 'default_user';

const parseStoredSources = (sources) => {
  if (!sources) return [];
  if (Array.isArray(sources)) return sources;
  try {
    const parsed = JSON.parse(sources);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
};

function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [pendingSend, setPendingSend] = useState(null);
  const [selectedLiterature, setSelectedLiterature] = useState(null);
  const [literatures, setLiteratures] = useState([]);
  const [literatureQuery, setLiteratureQuery] = useState('');
  const [editingLiterature, setEditingLiterature] = useState(null);
  const [literatureForm, setLiteratureForm] = useState({});
  const [savingLiterature, setSavingLiterature] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [reviewTopic, setReviewTopic] = useState('');
  const [reviewSource, setReviewSource] = useState('external');
  const [reviewMaxPapers, setReviewMaxPapers] = useState(10);
  const [reviewIncludeAbstract, setReviewIncludeAbstract] = useState(true);
  const [reviewLoading, setReviewLoading] = useState(false);
  const [reviewResult, setReviewResult] = useState(null);
  const [evalOpen, setEvalOpen] = useState(false);
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalResult, setEvalResult] = useState(null);
  const [evalError, setEvalError] = useState('');
  const [sessionId, setSessionId] = useState(null);
  const [sessions, setSessions] = useState([]);
  const [sidebarWidth, setSidebarWidth] = useState(320);
  const [dragging, setDragging] = useState(false);
  const [collapsedAnswers, setCollapsedAnswers] = useState({});
  const messagesEndRef = useRef(null);
  const activeSessionRef = useRef(null);
  const sendRequestRef = useRef(0);

  useEffect(() => {
    activeSessionRef.current = sessionId;
  }, [sessionId]);

  const handleDragStart = () => setDragging(true);
  useEffect(() => {
    if (!dragging) return;
    const onMove = (event) => setSidebarWidth(Math.max(220, Math.min(500, event.clientX)));
    const onUp = () => setDragging(false);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [dragging]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const loadLiteratures = useCallback(async (query = literatureQuery) => {
    try {
      const response = await api.listLiteratures(query);
      setLiteratures(response.data);
    } catch (error) {
      console.error('加载文献列表失败:', error);
    }
  }, [literatureQuery]);

  const loadSessions = useCallback(async () => {
    try {
      const response = await api.listSessions(USER_ID);
      setSessions(response.data);
    } catch (error) {
      console.error('加载会话列表失败:', error);
    }
  }, []);

  useEffect(() => {
    loadSessions();
  }, [loadSessions]);

  useEffect(() => {
    const timer = setTimeout(() => loadLiteratures(literatureQuery), 300);
    return () => clearTimeout(timer);
  }, [literatureQuery, loadLiteratures]);

  const openLiteratureEditor = async (literature) => {
    try {
      const response = await api.getLiterature(literature.id);
      const detail = response.data;
      setEditingLiterature(detail);
      setLiteratureForm({
        title: detail.title || '',
        authors: detail.authors || '',
        year: detail.year || '',
        venue: detail.venue || '',
        tags: detail.tags || '',
        category: detail.category || '',
        structured_notes: {
          ...emptyStructuredNotes(),
          ...(detail.structured_notes || {}),
        },
      });
    } catch (error) {
      console.error('加载文献详情失败:', error);
    }
  };

  const saveLiterature = async () => {
    if (!editingLiterature) return;
    setSavingLiterature(true);
    try {
      const response = await api.updateLiterature(editingLiterature.id, {
        title: literatureForm.title || '',
        authors: literatureForm.authors || '',
        year: literatureForm.year || '',
        venue: literatureForm.venue || '',
        tags: literatureForm.tags || '',
        category: literatureForm.category || '',
        structured_notes: literatureForm.structured_notes || emptyStructuredNotes(),
      });
      const updated = response.data;
      if (selectedLiterature?.id === updated.id) {
        setSelectedLiterature(updated);
      }
      setEditingLiterature(null);
      setLiteratureForm({});
      loadLiteratures();
    } catch (error) {
      console.error('保存文献信息失败:', error);
    } finally {
      setSavingLiterature(false);
    }
  };

  const isCurrentSessionSending = Boolean(
    pendingSend && pendingSend.sessionId === sessionId
  );

  const handleSend = async () => {
    if (!input.trim() || isCurrentSessionSending) return;
    if (selectedLiterature && selectedLiterature.parse_status && selectedLiterature.parse_status !== 'completed') {
      return;
    }

    const requestSessionId = sessionId;
    const requestId = sendRequestRef.current + 1;
    sendRequestRef.current = requestId;
    const userMessage = { role: 'user', text: input };
    setMessages((prev) => [...prev, userMessage]);
    const currentInput = input;
    setInput('');
    setPendingSend({ requestId, sessionId: requestSessionId });

    try {
      const payload = {
        message: currentInput,
        user_id: USER_ID,
        literature_id: selectedLiterature?.id,
      };
      if (requestSessionId) payload.session_id = requestSessionId;

      const response = await api.sendChat(payload);
      const responseSessionId = response.data.session_id || requestSessionId;
      const stillViewingRequest = activeSessionRef.current === requestSessionId
        || (Boolean(responseSessionId) && activeSessionRef.current === responseSessionId);

      if (response.data.session_id) {
        if (stillViewingRequest) {
          activeSessionRef.current = response.data.session_id;
          setSessionId(response.data.session_id);
        }
        loadSessions();
      }

      if (stillViewingRequest) {
        setMessages((prev) => [...prev, {
          role: 'assistant',
          text: response.data.response,
          sources: response.data.sources || [],
          referenced_papers: response.data.referenced_papers || [],
        }]);
      }
    } catch (error) {
      console.error('发送失败:', error);
      if (activeSessionRef.current === requestSessionId) {
        setMessages((prev) => [...prev, {
          role: 'assistant',
          text: '抱歉，发生了错误，请稍后重试',
          sources: [],
          referenced_papers: [],
        }]);
      }
    } finally {
      setPendingSend((prev) => (
        prev?.requestId === requestId ? null : prev
      ));
    }
  };

  const handleNewSession = async () => {
    if (sessionId && messages.length === 0) return;

    const existingEmptySession = sessions.find((session) => session.message_count === 0);
    if (existingEmptySession) {
      setSessionId(existingEmptySession.id);
      setMessages([]);
      setCollapsedAnswers({});
      return;
    }

    try {
      const response = await api.createSession({ user_id: USER_ID });
      setSessionId(response.data.id);
      setMessages([]);
      setCollapsedAnswers({});
      loadSessions();
    } catch (error) {
      console.error('创建会话失败:', error);
    }
  };

  const handleSwitchSession = async (id) => {
    try {
      const response = await api.getSession(id);
      setSessionId(id);
      const nextMessages = [];
      for (const message of (response.data.messages || [])) {
        if (message.role === 'user') {
          nextMessages.push({ role: 'user', text: message.content });
        } else if (message.role === 'assistant') {
          nextMessages.push({
            role: 'assistant',
            text: message.content,
            sources: parseStoredSources(message.sources),
            referenced_papers: [],
          });
        }
      }
      setMessages(nextMessages);
      setCollapsedAnswers({});
    } catch (error) {
      console.error('加载会话失败:', error);
    }
  };

  const handleRenameSession = async (id, title) => {
    await api.updateSession(id, { title });
    loadSessions();
  };

  const handleDeleteSession = async (id) => {
    if (!window.confirm('确定删除这个对话？')) return;
    await api.deleteSession(id);
    if (sessionId === id) {
      setSessionId(null);
      setMessages([]);
    }
    loadSessions();
  };

  const pollLiteratureStatus = async (literatureId, delay) => {
    if (!literatureId) return;
    await new Promise((resolve) => setTimeout(resolve, delay));
    const response = await api.getLiterature(literatureId);
    const detail = response.data;
    setLiteratures((prev) => prev.map((literature) => (
      literature.id === detail.id ? { ...literature, ...detail } : literature
    )));
    setSelectedLiterature((prev) => (
      prev?.id === detail.id ? detail : prev
    ));
    if (detail.parse_status === 'duplicate') {
      alert(detail.parse_error || '该论文已经在系统存在，无需重复上传');
      await loadLiteratures();
      if (detail.duplicate_of_id) {
        try {
          const existing = await api.getLiterature(detail.duplicate_of_id);
          setSelectedLiterature(existing.data);
        } catch (error) {
          setSelectedLiterature(null);
        }
      }
      return;
    }
    if (detail.parse_status === 'completed' || detail.parse_status === 'failed') return;
    if (delay < 15000) await pollLiteratureStatus(literatureId, delay * 2);
  };

  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    event.target.value = '';
    if (!file) return;

    setUploading(true);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const response = await api.uploadPdf(formData);
      const literatureId = response.data.literature_id;
      const message = response.data.message || '';

      if (message.includes('已存在')) {
        alert(message);
      }

      await loadLiteratures();
      if (literatureId) {
        const detail = await api.getLiterature(literatureId);
        setSelectedLiterature(detail.data);
        pollLiteratureStatus(literatureId, 2000);
      }
    } catch (error) {
      console.error('上传失败:', error);
      alert('文件上传失败，请重试');
    } finally {
      setUploading(false);
    }
  };

  const handleReparseLiterature = async (literature) => {
    try {
      const response = await api.reparseLiterature(literature.id);
      const updated = response.data;
      setLiteratures((prev) => prev.map((item) => (
        item.id === updated.id ? { ...item, ...updated } : item
      )));
      setSelectedLiterature((prev) => (
        prev?.id === updated.id ? updated : prev
      ));
      pollLiteratureStatus(updated.id, 2000);
    } catch (error) {
      console.error('重新解析失败:', error);
      alert('重新解析失败，请检查 PDF 文件是否仍然存在');
    }
  };

  const openReviewDialog = () => {
    setReviewTopic((prev) => prev || selectedLiterature?.title || '');
    setReviewOpen(true);
  };

  const handleGenerateReview = async () => {
    if (!reviewTopic.trim() || reviewLoading) return;
    setReviewLoading(true);
    try {
      const response = await api.generateReview({
        topic: reviewTopic.trim(),
        source: reviewSource,
        max_papers: reviewMaxPapers,
        include_abstract: reviewIncludeAbstract,
      });
      setReviewResult(response.data);
    } catch (error) {
      console.error('生成文献综述失败:', error);
      alert('生成文献综述失败，请稍后重试');
    } finally {
      setReviewLoading(false);
    }
  };

  const handleClearReview = () => {
    if (!reviewResult) return;
    if (!window.confirm('确定清空当前生成的文献综述？')) return;
    setReviewResult(null);
  };

  const handleExportReview = () => {
    if (!reviewResult) return;

    const papers = reviewResult.papers || [];
    const lines = [
      `# ${reviewTopic || '文献综述'}`,
      '',
      `- 来源：${reviewResult.source === 'local' ? '本地文献库' : '外部检索'}`,
      `- 论文数：${papers.length}`,
      '',
      '## 综述正文',
      '',
      reviewResult.summary || '',
    ];

    if (papers.length > 0) {
      lines.push('', '## 参考论文', '');
      papers.forEach((paper, index) => {
        const meta = [paper.authors, paper.year, paper.venue, paper.source].filter(Boolean).join(' · ');
        lines.push(`${index + 1}. ${paper.title || `论文 ${index + 1}`}`);
        if (meta) lines.push(`   ${meta}`);
      });
    }

    const evidenceSummary = reviewResult.evidence_summary || [];
    if (evidenceSummary.length > 0) {
      lines.push('', '## 证据覆盖', '');
      evidenceSummary.forEach((item, index) => {
        const meta = [
          item.year,
          item.venue,
          ...(item.sections || []),
          ...(item.pages || []).map((page) => `p. ${page}`),
        ].filter(Boolean).join(' · ');
        const refs = (item.refs || []).join(', ');
        lines.push(`${index + 1}. ${item.title || `文献 ${index + 1}`}${refs ? `（${refs}）` : ''}`);
        if (meta) lines.push(`   ${meta}`);
      });
    }

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const safeTopic = (reviewTopic || 'literature-review')
      .trim()
      .replace(/[^\w\u4e00-\u9fa5-]+/g, '_')
      .replace(/_+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 80) || 'literature-review';
    link.href = url;
    link.download = `${safeTopic}.md`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const openEvalDialog = () => {
    setEvalOpen(true);
    setEvalError('');
  };

  const handleRunEval = async () => {
    if (evalLoading) return;
    setEvalLoading(true);
    setEvalError('');
    try {
      const response = await api.runRagEval({ max_cases: 5 });
      setEvalResult(response.data);
    } catch (error) {
      console.error('运行 RAG 质量检查失败:', error);
      setEvalError(error.response?.data?.detail || '运行 RAG 质量检查失败，请稍后重试');
    } finally {
      setEvalLoading(false);
    }
  };

  return (
    <Box sx={{ display: 'flex', height: '100vh', bgcolor: 'grey.50' }}>
      <Box sx={{ width: sidebarWidth, display: 'flex', flexDirection: 'column', bgcolor: 'white', flexShrink: 0, overflow: 'hidden' }}>
        <SessionPanel
          sessions={sessions}
          activeSessionId={sessionId}
          onNewSession={handleNewSession}
          onSelectSession={handleSwitchSession}
          onRenameSession={handleRenameSession}
          onDeleteSession={handleDeleteSession}
        />

        <Divider />

        <LiteraturePanel
          literatures={literatures}
          selectedLiterature={selectedLiterature}
          literatureQuery={literatureQuery}
          uploading={uploading}
          onQueryChange={setLiteratureQuery}
          onFileUpload={handleFileUpload}
          onSelectLiterature={setSelectedLiterature}
          onEditLiterature={openLiteratureEditor}
          onReparseLiterature={handleReparseLiterature}
        />
      </Box>

      <Box
        onMouseDown={handleDragStart}
        sx={{
          width: 4,
          cursor: 'col-resize',
          bgcolor: dragging ? 'primary.light' : 'transparent',
          transition: dragging ? 'none' : 'background-color 0.2s',
          '&:hover': { bgcolor: 'primary.light', opacity: 0.6 },
          flexShrink: 0,
        }}
      />

      <ChatPanel
        messages={messages}
        input={input}
        loading={isCurrentSessionSending}
        selectedLiterature={selectedLiterature}
        collapsedAnswers={collapsedAnswers}
        messagesEndRef={messagesEndRef}
        onInputChange={setInput}
        onSend={handleSend}
        onClearSelectedLiterature={() => setSelectedLiterature(null)}
        onToggleAnswer={(index) => setCollapsedAnswers((prev) => ({
          ...prev,
          [index]: !prev[index],
        }))}
        onOpenReview={openReviewDialog}
        onOpenEval={openEvalDialog}
      />

      <LiteratureEditorDialog
        open={Boolean(editingLiterature)}
        form={literatureForm}
        saving={savingLiterature}
        onClose={() => setEditingLiterature(null)}
        onSave={saveLiterature}
        onChange={setLiteratureForm}
      />

      <ReviewDialog
        open={reviewOpen}
        topic={reviewTopic}
        source={reviewSource}
        maxPapers={reviewMaxPapers}
        includeAbstract={reviewIncludeAbstract}
        loading={reviewLoading}
        result={reviewResult}
        onClose={() => setReviewOpen(false)}
        onTopicChange={setReviewTopic}
        onSourceChange={setReviewSource}
        onMaxPapersChange={setReviewMaxPapers}
        onIncludeAbstractChange={setReviewIncludeAbstract}
        onGenerate={handleGenerateReview}
        onClear={handleClearReview}
        onExport={handleExportReview}
      />

      <EvalDialog
        open={evalOpen}
        loading={evalLoading}
        result={evalResult}
        error={evalError}
        onClose={() => setEvalOpen(false)}
        onRun={handleRunEval}
      />
    </Box>
  );
}

export default App;
