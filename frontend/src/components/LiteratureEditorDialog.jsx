import {
  Box,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  TextField,
  Typography,
} from '@mui/material';
import { NOTE_FIELDS, emptyStructuredNotes } from '../constants/literature';

export default function LiteratureEditorDialog({
  open,
  form,
  saving,
  onClose,
  onSave,
  onChange,
}) {
  return (
    <Dialog
      open={open}
      onClose={onClose}
      fullWidth
      maxWidth="sm"
    >
      <DialogTitle>编辑文献信息</DialogTitle>
      <DialogContent dividers>
        <Box sx={{ display: 'grid', gap: 1.5, pt: 0.5 }}>
          <TextField
            label="标题"
            size="small"
            value={form.title || ''}
            onChange={(event) => onChange((prev) => ({ ...prev, title: event.target.value }))}
            fullWidth
          />
          <TextField
            label="作者"
            size="small"
            value={form.authors || ''}
            onChange={(event) => onChange((prev) => ({ ...prev, authors: event.target.value }))}
            fullWidth
          />
          <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 1.5 }}>
            <TextField
              label="年份"
              size="small"
              value={form.year || ''}
              onChange={(event) => onChange((prev) => ({ ...prev, year: event.target.value }))}
            />
            <TextField
              label="会议/期刊"
              size="small"
              value={form.venue || ''}
              onChange={(event) => onChange((prev) => ({ ...prev, venue: event.target.value }))}
            />
          </Box>
          <TextField
            label="标签"
            size="small"
            placeholder="例如：diffusion, generation, LDM"
            value={form.tags || ''}
            onChange={(event) => onChange((prev) => ({ ...prev, tags: event.target.value }))}
            fullWidth
          />
          <TextField
            label="分类"
            size="small"
            placeholder="例如：图像生成"
            value={form.category || ''}
            onChange={(event) => onChange((prev) => ({ ...prev, category: event.target.value }))}
            fullWidth
          />
          <Box>
            <Typography variant="subtitle2" sx={{ mb: 1 }}>
              结构化笔记
            </Typography>
            <Box sx={{ display: 'grid', gap: 1.25 }}>
              {NOTE_FIELDS.map(([key, label]) => (
                <TextField
                  key={key}
                  label={label}
                  value={form.structured_notes?.[key] || ''}
                  onChange={(event) => onChange((prev) => ({
                    ...prev,
                    structured_notes: {
                      ...emptyStructuredNotes(),
                      ...(prev.structured_notes || {}),
                      [key]: event.target.value,
                    },
                  }))}
                  fullWidth
                  multiline
                  minRows={key === 'core_contribution' || key === 'method_summary' ? 3 : 2}
                />
              ))}
            </Box>
          </Box>
        </Box>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={saving}>
          取消
        </Button>
        <Button variant="contained" onClick={onSave} disabled={saving}>
          {saving ? '保存中...' : '保存'}
        </Button>
      </DialogActions>
    </Dialog>
  );
}
