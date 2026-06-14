import { useMemo, useState } from 'react';
import {
  Box,
  Button,
  Chip,
  Dialog,
  DialogContent,
  DialogTitle,
  IconButton,
  Typography,
} from '@mui/material';
import CloseIcon from '@mui/icons-material/Close';
import OpenInNewIcon from '@mui/icons-material/OpenInNew';
import PictureAsPdfIcon from '@mui/icons-material/PictureAsPdf';
import { API_BASE_URL } from '../services/api';

const sourcePdfUrl = (source) => {
  if (!source?.literature_id || source.literature_id === '?') return '';
  if (hasHighlight(source) && source.page_num) {
    const params = new URLSearchParams({
      page_num: String(source.page_num),
      x: String(source.highlight_x),
      y: String(source.highlight_y),
      w: String(source.highlight_w),
      h: String(source.highlight_h),
    });
    return `${API_BASE_URL}/literature/${source.literature_id}/pdf/highlight?${params.toString()}#page=${source.page_num}`;
  }
  const base = `${API_BASE_URL}/literature/${source.literature_id}/pdf`;
  return source.page_num ? `${base}#page=${source.page_num}` : base;
};

const canPreviewSource = (source) => Boolean(source?.literature_id && source.literature_id !== '?');

function hasHighlight(source) {
  return (
  Number.isFinite(Number(source?.highlight_x)) &&
  Number.isFinite(Number(source?.highlight_y)) &&
  Number.isFinite(Number(source?.highlight_w)) &&
  Number.isFinite(Number(source?.highlight_h)) &&
  Number(source.highlight_w) > 0 &&
  Number(source.highlight_h) > 0
  );
}

export default function SourceReferences({ sources }) {
  const [previewSource, setPreviewSource] = useState(null);
  const previewUrl = useMemo(() => sourcePdfUrl(previewSource), [previewSource]);

  if (!sources || sources.length === 0) return null;

  return (
    <Box sx={{ mt: 1.5, pt: 1, borderTop: 1, borderColor: 'divider' }}>
      <Typography variant="caption" color="text.secondary" fontWeight="bold">
        来源（{sources.length} 条）
      </Typography>
      <Box sx={{ display: 'grid', gap: 0.75, mt: 0.75 }}>
        {sources.map((source) => (
          <Box
            key={`${source.ref}-${source.literature_id}-${source.chunk_index}`}
            sx={{
              p: 1,
              border: 1,
              borderColor: 'divider',
              borderRadius: 1,
              bgcolor: 'grey.50',
            }}
          >
            <Box sx={{ display: 'flex', gap: 0.75, alignItems: 'flex-start' }}>
              <PictureAsPdfIcon color="primary" sx={{ fontSize: 18, mt: 0.1, flexShrink: 0 }} />
              <Box sx={{ minWidth: 0, flex: 1 }}>
                <Typography variant="caption" color="primary" fontWeight={700} display="block" sx={{ lineHeight: 1.35 }}>
                  [{source.ref}] {source.title || `文献 ${source.literature_id}`}
                </Typography>
                <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5, mt: 0.5 }}>
                  <Chip
                    size="small"
                    label={source.page_num ? `p. ${source.page_num}` : `chunk ${source.chunk_index ?? 0}`}
                    sx={{ height: 20, fontSize: 11 }}
                  />
                  {source.venue && <Chip size="small" label={source.venue} sx={{ height: 20, fontSize: 11 }} />}
                  {source.year && <Chip size="small" label={source.year} sx={{ height: 20, fontSize: 11 }} />}
                </Box>
              </Box>
              <Button
                size="small"
                variant="outlined"
                startIcon={<OpenInNewIcon />}
                onClick={() => setPreviewSource(source)}
                disabled={!canPreviewSource(source)}
                sx={{ flexShrink: 0, whiteSpace: 'nowrap' }}
              >
                查看原页
              </Button>
            </Box>
          </Box>
        ))}
      </Box>

      <Dialog
        open={Boolean(previewSource)}
        onClose={() => setPreviewSource(null)}
        fullWidth
        maxWidth="lg"
      >
        <DialogTitle sx={{ pr: 6 }}>
          <Typography variant="subtitle1" noWrap>
            {previewSource?.title || `文献 ${previewSource?.literature_id || ''}`}
          </Typography>
          <Typography variant="caption" color="text.secondary">
            {previewSource?.page_num ? `第 ${previewSource.page_num} 页` : '页码未知'}
          </Typography>
          <IconButton
            aria-label="关闭"
            onClick={() => setPreviewSource(null)}
            sx={{ position: 'absolute', right: 8, top: 8 }}
          >
            <CloseIcon />
          </IconButton>
        </DialogTitle>
        <DialogContent dividers sx={{ p: 0, height: '78vh' }}>
          {previewUrl ? (
            <Box
              component="iframe"
              src={previewUrl}
              title="PDF 来源预览"
              sx={{ width: '100%', height: '100%', border: 0, display: 'block' }}
            />
          ) : (
            <Box sx={{ p: 2 }}>
              <Typography variant="body2" color="text.secondary">
                当前来源没有可预览的 PDF。
              </Typography>
            </Box>
          )}
        </DialogContent>
      </Dialog>
    </Box>
  );
}
