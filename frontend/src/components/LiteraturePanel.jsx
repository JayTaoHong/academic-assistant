import {
  Box,
  Button,
  Chip,
  CircularProgress,
  IconButton,
  List,
  ListItemButton,
  ListItemText,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import EditIcon from '@mui/icons-material/Edit';
import SearchIcon from '@mui/icons-material/Search';
import { parseStatusMeta } from '../constants/literature';

export default function LiteraturePanel({
  literatures,
  selectedLiterature,
  literatureQuery,
  uploading,
  onQueryChange,
  onFileUpload,
  onSelectLiterature,
  onEditLiterature,
  onReparseLiterature,
}) {
  return (
    <Box sx={{ flex: 1, overflow: 'auto' }}>
      <Box sx={{ p: 2 }}>
        <Button
          component="label"
          variant="outlined"
          startIcon={<CloudUploadIcon />}
          fullWidth
          size="small"
          disabled={uploading}
        >
          {uploading ? <CircularProgress size={20} /> : '上传 PDF'}
          <input type="file" hidden accept=".pdf" onChange={onFileUpload} />
        </Button>
      </Box>

      <Typography variant="subtitle2" sx={{ px: 2, pb: 0.5, color: 'text.secondary' }}>
        我的文献 ({literatures.length})
      </Typography>
      <Box sx={{ px: 2, pb: 1 }}>
        <TextField
          fullWidth
          size="small"
          placeholder="搜索文献..."
          value={literatureQuery}
          onChange={(event) => onQueryChange(event.target.value)}
          InputProps={{
            startAdornment: <SearchIcon sx={{ mr: 0.75, fontSize: 18, color: 'text.secondary' }} />,
          }}
        />
      </Box>
      <List dense>
        {literatures.map((literature) => {
          const statusMeta = parseStatusMeta(literature.parse_status);
          return (
            <ListItemButton
              key={literature.id}
              selected={selectedLiterature?.id === literature.id}
              onClick={() => onSelectLiterature(
                selectedLiterature?.id === literature.id ? null : literature
              )}
              sx={{ px: 2 }}
            >
              <ListItemText
                primary={
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, minWidth: 0 }}>
                    <Typography variant="body2" noWrap sx={{ fontSize: 13, flex: 1 }}>
                      {literature.title}
                    </Typography>
                    <Tooltip title="编辑文献信息">
                      <IconButton
                        size="small"
                        onClick={(event) => {
                          event.stopPropagation();
                          onEditLiterature(literature);
                        }}
                        sx={{ width: 24, height: 24, flexShrink: 0 }}
                      >
                        <EditIcon sx={{ fontSize: 15 }} />
                      </IconButton>
                    </Tooltip>
                  </Box>
                }
                secondary={
                  <Box sx={{ mt: 0.4 }}>
                    <Typography variant="caption" color="text.secondary" noWrap display="block">
                      {literature.authors}
                    </Typography>
                    <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.4, mt: 0.5 }}>
                      {literature.parse_status && literature.parse_status !== 'completed' && (
                        <Chip
                          label={statusMeta.label}
                          color={statusMeta.color}
                          size="small"
                          sx={{ height: 18, fontSize: 10 }}
                        />
                      )}
                      {literature.year && <Chip label={literature.year} size="small" sx={{ height: 18, fontSize: 10 }} />}
                      {literature.venue && <Chip label={literature.venue} size="small" sx={{ height: 18, fontSize: 10 }} />}
                      {literature.category && <Chip label={literature.category} size="small" sx={{ height: 18, fontSize: 10 }} />}
                      {(literature.tags || '').split(',').map((tag) => tag.trim()).filter(Boolean).slice(0, 2).map((tag) => (
                        <Chip key={tag} label={tag} variant="outlined" size="small" sx={{ height: 18, fontSize: 10 }} />
                      ))}
                    </Box>
                    {literature.structured_notes?.core_contribution && (
                      <Typography variant="caption" color="text.secondary" noWrap display="block" sx={{ mt: 0.5 }}>
                        {literature.structured_notes.core_contribution}
                      </Typography>
                    )}
                    {literature.parse_status === 'failed' && (
                      <Box sx={{ mt: 0.5 }}>
                        {literature.parse_error && (
                          <Typography variant="caption" color="error" noWrap display="block">
                            {literature.parse_error}
                          </Typography>
                        )}
                        <Button
                          size="small"
                          variant="text"
                          onClick={(event) => {
                            event.stopPropagation();
                            onReparseLiterature(literature);
                          }}
                          sx={{ mt: 0.25, minHeight: 22, px: 0, fontSize: 12 }}
                        >
                          重新解析
                        </Button>
                      </Box>
                    )}
                  </Box>
                }
              />
            </ListItemButton>
          );
        })}
        {literatures.length === 0 && (
          <Typography variant="body2" color="text.secondary" sx={{ px: 2, py: 1 }}>
            暂无文献，上传 PDF 开始
          </Typography>
        )}
      </List>
    </Box>
  );
}
