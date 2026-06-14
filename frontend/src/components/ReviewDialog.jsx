import {
  Box,
  Button,
  Checkbox,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
  MenuItem,
  Select,
  TextField,
  Typography,
} from '@mui/material';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline';
import DownloadIcon from '@mui/icons-material/Download';
import MarkdownMessage from './MarkdownMessage';
import SourceReferences from './SourceReferences';

export default function ReviewDialog({
  open,
  topic,
  source,
  maxPapers,
  includeAbstract,
  loading,
  result,
  onClose,
  onTopicChange,
  onSourceChange,
  onMaxPapersChange,
  onIncludeAbstractChange,
  onGenerate,
  onClear,
  onExport,
}) {
  const paperCount = Number(maxPapers) || 1;
  const evidenceSummary = result?.evidence_summary || [];

  return (
    <Dialog open={open} onClose={loading ? undefined : onClose} fullWidth maxWidth="md">
      <DialogTitle>文献综述</DialogTitle>
      <DialogContent dividers>
        <Box sx={{ display: 'grid', gap: 1.5 }}>
          <TextField
            label="研究主题"
            size="small"
            value={topic}
            onChange={(event) => onTopicChange(event.target.value)}
            fullWidth
            autoFocus
          />
          <Box sx={{ display: 'flex', gap: 1.5, alignItems: 'center', flexWrap: 'wrap' }}>
            <Select
              size="small"
              value={source}
              onChange={(event) => onSourceChange(event.target.value)}
              sx={{ minWidth: 150 }}
            >
              <MenuItem value="external">外部检索</MenuItem>
              <MenuItem value="local">本地文献库</MenuItem>
            </Select>
            <TextField
              label="论文数"
              size="small"
              type="number"
              value={paperCount}
              onChange={(event) => onMaxPapersChange(Math.max(1, Math.min(30, Number(event.target.value) || 1)))}
              inputProps={{ min: 1, max: 30 }}
              sx={{ width: 120 }}
            />
            <FormControlLabel
              control={(
                <Checkbox
                  checked={includeAbstract}
                  onChange={(event) => onIncludeAbstractChange(event.target.checked)}
                />
              )}
              label="包含摘要"
            />
          </Box>

          {loading && (
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, py: 2 }}>
              <CircularProgress size={20} />
              <Typography variant="body2" color="text.secondary">
                正在生成
              </Typography>
            </Box>
          )}

          {result && (
            <Box sx={{ display: 'grid', gap: 1.5 }}>
              <Box>
                <Typography variant="subtitle2" sx={{ mb: 0.75 }}>
                  综述正文
                </Typography>
                <MarkdownMessage text={result.summary || ''} />
              </Box>

              {result.papers && result.papers.length > 0 && (
                <Box sx={{ borderTop: 1, borderColor: 'divider', pt: 1 }}>
                  <Typography variant="subtitle2" sx={{ mb: 0.75 }}>
                    {result.source === 'local' ? '本地论文' : '检索论文'} ({result.papers.length})
                  </Typography>
                  <Box sx={{ display: 'grid', gap: 0.75 }}>
                    {result.papers.map((paper, index) => (
                      <Box key={`${paper.title || index}-${paper.year || index}`}>
                        <Typography variant="body2" fontWeight={700}>
                          {paper.title || `论文 ${index + 1}`}
                        </Typography>
                        <Typography variant="caption" color="text.secondary" display="block">
                          {[paper.authors, paper.year, paper.venue, paper.source].filter(Boolean).join(' · ')}
                        </Typography>
                      </Box>
                    ))}
                  </Box>
                </Box>
              )}
              {evidenceSummary.length > 0 && (
                <Box sx={{ borderTop: 1, borderColor: 'divider', pt: 1 }}>
                  <Typography variant="subtitle2" sx={{ mb: 0.75 }}>
                    证据覆盖 ({evidenceSummary.length})
                  </Typography>
                  <Box sx={{ display: 'grid', gap: 1 }}>
                    {evidenceSummary.map((item, index) => (
                      <Box key={`${item.title || index}-${item.year || index}`}>
                        <Typography variant="body2" fontWeight={700}>
                          {item.title || `文献 ${index + 1}`}
                        </Typography>
                        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5, mt: 0.5 }}>
                          {(item.refs || []).map((ref) => (
                            <Chip key={ref} size="small" label={ref} sx={{ height: 20, fontSize: 11 }} />
                          ))}
                          {(item.sections || []).map((section) => (
                            <Chip key={section} size="small" label={section} sx={{ height: 20, fontSize: 11 }} />
                          ))}
                          {(item.pages || []).map((page) => (
                            <Chip key={page} size="small" label={`p. ${page}`} sx={{ height: 20, fontSize: 11 }} />
                          ))}
                        </Box>
                      </Box>
                    ))}
                  </Box>
                </Box>
              )}
              {result.sources && result.sources.length > 0 && (
                <SourceReferences sources={result.sources} />
              )}
            </Box>
          )}
        </Box>
      </DialogContent>
      <DialogActions>
        {result && (
          <>
            <Button
              color="inherit"
              startIcon={<DeleteOutlineIcon />}
              onClick={onClear}
              disabled={loading}
            >
              清空
            </Button>
            <Button
              startIcon={<DownloadIcon />}
              onClick={onExport}
              disabled={loading}
            >
              导出 MD
            </Button>
          </>
        )}
        <Button onClick={onClose} disabled={loading}>
          关闭
        </Button>
        <Button
          variant="contained"
          onClick={onGenerate}
          disabled={loading || !topic.trim()}
        >
          {loading ? '生成中...' : '生成综述'}
        </Button>
      </DialogActions>
    </Dialog>
  );
}
