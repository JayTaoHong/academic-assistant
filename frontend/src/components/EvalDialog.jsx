import {
  Box,
  Button,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  LinearProgress,
  Typography,
} from '@mui/material';
import AssessmentIcon from '@mui/icons-material/Assessment';

const percent = (value) => `${Math.round((Number(value) || 0) * 100)}%`;

const CHECK_DESCRIPTIONS = {
  non_empty_answer: '回答不能为空。',
  keywords: '回答中要包含该用例预期的核心关键词。',
  forbidden_phrases: '回答不能出现该用例禁止的表达，比如无依据的拒答或不确定表述。',
  citation_marker: '需要引用时，回答正文必须出现有效的引用编号，比如 [1]。',
  sources_returned: '需要引用时，接口必须返回来源片段列表。',
  valid_citation_markers: '正文里的引用编号必须能对应到返回的 sources，不能引用不存在的编号。',
  min_sources: '返回的来源数量要达到用例设置的最低要求。',
  expected_source_literature_ids: '来源必须指向预期的本地论文，避免答对了但引用错论文。',
  expected_source_keywords: '来源片段内容要包含预期关键词，检查检索证据是否真正相关。',
  expected_source_title_keywords: '来源标题要包含预期关键词，检查是否命中了目标论文。',
};

export default function EvalDialog({
  open,
  loading,
  result,
  error,
  onClose,
  onRun,
}) {
  const checkEntries = result?.check_summary ? Object.entries(result.check_summary) : [];
  const failedCases = result?.failed_cases || [];

  return (
    <Dialog open={open} onClose={loading ? undefined : onClose} fullWidth maxWidth="md">
      <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <AssessmentIcon color="primary" />
        RAG 质量检查
      </DialogTitle>
      <DialogContent dividers>
        <Box sx={{ display: 'grid', gap: 1.5 }}>
          <Box sx={{ border: 1, borderColor: 'divider', borderRadius: 1, p: 1.25 }}>
            <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
              评测集来源
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.7 }}>
              来自项目内置的固定回归用例：
              {result?.dataset || 'evals/datasets/qa_cases.jsonl'}。这些用例是针对当前本地论文库和 RAG
              链路手工编写的，不是公开通用排行榜，主要用来观察改代码后问答、检索、引用有没有退化。
            </Typography>
          </Box>

          {loading && (
            <Box sx={{ display: 'grid', gap: 1, py: 1 }}>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <CircularProgress size={20} />
                <Typography variant="body2" color="text.secondary">
                  正在运行固定评测用例
                </Typography>
              </Box>
              <LinearProgress />
            </Box>
          )}

          {error && (
            <Typography variant="body2" color="error">
              {error}
            </Typography>
          )}

          {result && (
            <>
              <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1 }}>
                <Chip
                  color={result.pass_rate >= 0.8 ? 'success' : result.pass_rate >= 0.5 ? 'warning' : 'error'}
                  label={`通过率 ${percent(result.pass_rate)}`}
                />
                <Chip label={`${result.passed}/${result.total} 通过`} />
                <Chip label={`平均延迟 ${result.avg_latency_ms} ms`} />
              </Box>

              {checkEntries.length > 0 && (
                <Box sx={{ borderTop: 1, borderColor: 'divider', pt: 1 }}>
                  <Typography variant="subtitle2" sx={{ mb: 0.75 }}>
                    检查项
                  </Typography>
                  <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 0.75 }}>
                    {checkEntries.map(([name, item]) => (
                      <Box key={name} sx={{ border: 1, borderColor: 'divider', borderRadius: 1, p: 1 }}>
                        <Typography variant="body2" fontWeight={700}>
                          {name}
                        </Typography>
                        <Typography variant="caption" color="text.secondary" display="block">
                          {item.passed}/{item.total} · {percent(item.pass_rate)}
                        </Typography>
                        <Typography variant="caption" color="text.secondary" display="block" sx={{ mt: 0.5, lineHeight: 1.5 }}>
                          {CHECK_DESCRIPTIONS[name] || '自定义评测检查项。'}
                        </Typography>
                      </Box>
                    ))}
                  </Box>
                </Box>
              )}

              <Box sx={{ borderTop: 1, borderColor: 'divider', pt: 1 }}>
                <Typography variant="subtitle2" sx={{ mb: 0.75 }}>
                  失败用例 ({failedCases.length})
                </Typography>
                {failedCases.length === 0 ? (
                  <Typography variant="body2" color="text.secondary">
                    当前评测用例全部通过
                  </Typography>
                ) : (
                  <Box sx={{ display: 'grid', gap: 0.75 }}>
                    {failedCases.map((item) => (
                      <Box key={item.case_id} sx={{ border: 1, borderColor: 'divider', borderRadius: 1, p: 1 }}>
                        <Typography variant="body2" fontWeight={700}>
                          {item.case_id}
                        </Typography>
                        <Typography variant="caption" color="text.secondary" display="block">
                          失败项：{(item.failed_checks || []).join(', ') || 'request_error'}
                        </Typography>
                        {item.description && (
                          <Typography variant="caption" color="text.secondary" display="block">
                            说明：{item.description}
                          </Typography>
                        )}
                        {item.question && (
                          <Typography variant="caption" color="text.secondary" display="block">
                            问题：{item.question}
                          </Typography>
                        )}
                        {item.error && (
                          <Typography variant="caption" color="error" display="block">
                            {item.error}
                          </Typography>
                        )}
                      </Box>
                    ))}
                  </Box>
                )}
              </Box>
            </>
          )}
        </Box>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={loading}>
          关闭
        </Button>
        <Button variant="contained" onClick={onRun} disabled={loading}>
          {loading ? '运行中...' : '运行检查'}
        </Button>
      </DialogActions>
    </Dialog>
  );
}
