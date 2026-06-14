import { useState } from 'react';
import { IconButton, ListItemButton, ListItemText, TextField } from '@mui/material';
import DeleteIcon from '@mui/icons-material/Delete';

const formatSessionDate = (session) => {
  const value = session.updated_at || session.created_at;
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleDateString();
};

export default function SessionItem({ session, active, onSelect, onRename, onDelete }) {
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(session.title);

  const handleDoubleClick = () => setEditing(true);
  const handleBlur = () => {
    setEditing(false);
    if (title.trim() && title !== session.title) {
      onRename(title.trim());
    } else {
      setTitle(session.title);
    }
  };

  return (
    <ListItemButton
      selected={active}
      onClick={onSelect}
      onDoubleClick={handleDoubleClick}
      sx={{ px: 2, position: 'relative', '&:hover .delete-btn': { opacity: 1 } }}
    >
      {editing ? (
        <TextField
          size="small"
          value={title}
          onChange={(event) => setTitle(event.target.value)}
          onBlur={handleBlur}
          onKeyDown={(event) => { if (event.key === 'Enter') handleBlur(); }}
          autoFocus
          fullWidth
          onClick={(event) => event.stopPropagation()}
          sx={{ my: 0.5 }}
        />
      ) : (
        <ListItemText
          primary={session.title || '新对话'}
          secondary={`${session.message_count} 条消息 · ${formatSessionDate(session)}`}
          primaryTypographyProps={{ noWrap: true, fontSize: 14 }}
          secondaryTypographyProps={{ fontSize: 12 }}
        />
      )}
      {!editing && (
        <IconButton
          className="delete-btn"
          size="small"
          onClick={(event) => { event.stopPropagation(); onDelete(); }}
          sx={{ opacity: 0, transition: 'opacity 0.2s' }}
        >
          <DeleteIcon fontSize="small" />
        </IconButton>
      )}
    </ListItemButton>
  );
}
